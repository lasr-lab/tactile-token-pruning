"""Hydra entrypoint for training reference-conditioned SITR tasks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src.task_runtime import (
    build_dataloader,
    build_scorer,
    build_sensor_datasets,
    build_task,
    concatenate_sensor_datasets,
    configure_deterministic_execution,
    save_reproducibility_metadata,
)
from src.trainer import MyCustomTrainer
from src.utils.wandb import WandbRun, init_wandb

LOGGER = logging.getLogger(__name__)


def run(config: DictConfig, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Train one configured SITR task and return its best validation metrics."""
    runtime_dir = Path(output_dir) if output_dir is not None else Path(
        HydraConfig.get().runtime.output_dir
        if HydraConfig.initialized()
        else Path(config.paths.output_root) / config.experiment_name
    )
    runtime_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint.dir = str(runtime_dir / "checkpoints")
    config.wandb.save_dir = str(runtime_dir)
    deterministic = bool(config.reproducibility.deterministic)
    configure_deterministic_execution(deterministic)
    L.seed_everything(int(config.seed), workers=True)
    metadata = save_reproducibility_metadata(config, runtime_dir)
    LOGGER.info("seed=%s deterministic=%s", metadata["seed"], deterministic)

    wandb_run: WandbRun | None = None
    if config.wandb.enabled:
        wandb_config = OmegaConf.to_container(config.wandb, resolve=True)
        assert isinstance(wandb_config, dict)
        resolved_config = metadata["config"]
        assert isinstance(resolved_config, dict)
        wandb_run = init_wandb(wandb_config, run_config=resolved_config)
        wandb_run.log(
            {
                "reproducibility/seed": metadata["seed"],
                "reproducibility/deterministic": deterministic,
            }
        )

    scorer = build_scorer(config)
    task = build_task(config, scorer)
    train_sensor_datasets = build_sensor_datasets(
        config,
        config.data.train.split,
        config.data.train.sample_index_range,
        # IMPORTANT: True here does not enable augmentation by itself.
        # Augmentation must also be enabled in the dataset config.
        augment=True,
    )
    validation_sensor_datasets = build_sensor_datasets(
        config,
        config.data.validation.split,
        config.data.validation.sample_index_range,
        augment=False,
    )

    train_loader = build_dataloader(
        concatenate_sensor_datasets(train_sensor_datasets),
        config.loader,
        shuffle=True,
        seed=int(config.seed),
    )
    validation_loader = build_dataloader(
        concatenate_sensor_datasets(validation_sensor_datasets),
        config.loader,
        shuffle=False,
        seed=int(config.seed),
    )
    trainer_config = OmegaConf.to_container(config.trainer, resolve=True)
    assert isinstance(trainer_config, dict)
    trainer = MyCustomTrainer(
        **trainer_config,
        checkpoint_dir=str(runtime_dir / "checkpoints"),
        checkpoint_monitor=config.checkpoint.monitor,
        checkpoint_mode=config.checkpoint.mode,
        validation_metrics_path=runtime_dir / "validation" / "validation_metrics.json",
        wandb=wandb_run,
    )
    best_metrics = trainer.fit(
        task,
        train_loader,
        validation_loader,
    )
    assert isinstance(best_metrics, dict)
    return best_metrics


@hydra.main(version_base=None, config_path="../configs", config_name="train_task")
def main(config: DictConfig) -> None:
    """Run the configured training task."""
    run(config)


if __name__ == "__main__":
    main()
