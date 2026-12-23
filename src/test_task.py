"""Hydra entrypoint for best-checkpoint SITR evaluation."""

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
    build_sensor_datasets,
    build_task,
    concatenate_sensor_datasets,
    configure_deterministic_execution,
    save_metrics,
    save_reproducibility_metadata,
)
from src.trainer import MyCustomTrainer
from src.utils.wandb import WandbRun, init_wandb

LOGGER = logging.getLogger(__name__)


def run(config: DictConfig, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Load ``best.ckpt`` and evaluate the configured data selection."""
    runtime_dir = Path(output_dir) if output_dir is not None else Path(
        HydraConfig.get().runtime.output_dir
        if HydraConfig.initialized()
        else Path(config.paths.output_root) / config.experiment_name
    )
    runtime_dir.mkdir(parents=True, exist_ok=True)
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

    task = build_task(config)
    evaluation_split = str(config.evaluation_split)
    evaluation_data = config.data[evaluation_split]
    evaluation_sensor_datasets = build_sensor_datasets(
        config,
        evaluation_data.split,
        evaluation_data.sample_index_range,
        augment=False,
    )
    evaluation_loader = build_dataloader(
        concatenate_sensor_datasets(evaluation_sensor_datasets),
        config.loader,
        shuffle=False,
        seed=int(config.seed),
    )
    trainer_config = OmegaConf.to_container(config.trainer, resolve=True)
    assert isinstance(trainer_config, dict)
    trainer = MyCustomTrainer(
        **trainer_config,
        wandb=wandb_run if evaluation_split == "test" else None,
    )
    metrics = trainer.test(
        task,
        evaluation_loader,
        str(Path(config.checkpoint.dir) / config.checkpoint.name),
    )
    assert isinstance(metrics, dict)
    values = save_metrics(metrics, runtime_dir, f"{evaluation_split}_metrics.json")
    if wandb_run is not None:
        wandb_run.log(
            {
                f"final_{evaluation_split}/{name}": value
                for name, value in values.items()
            }
        )
    return values


@hydra.main(version_base=None, config_path="../configs", config_name="test_task")
def main(config: DictConfig) -> None:
    """Run the configured best-checkpoint evaluation."""
    run(config)


if __name__ == "__main__":
    main()
