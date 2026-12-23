"""Hydra entrypoint for applying pruning to a dense trained checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from src import test_task


def run(config: DictConfig, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Resolve one dense checkpoint and delegate to the standard evaluator."""
    if config.experiment.name not in ("pretrain", "scratch"):
        raise ValueError("drop-in evaluation requires experiment=pretrain or scratch")
    if bool(config.tome.enabled):
        raise ValueError("drop-in evaluation does not support ToMe")
    experiment_dir = Path(config.dense_source.experiment_dir)
    checkpoints = sorted(experiment_dir.glob("*/checkpoints/best.ckpt"))
    if len(checkpoints) != 1:
        raise ValueError(
            f"Expected exactly one dense checkpoint in {experiment_dir}, "
            f"found {len(checkpoints)}: {checkpoints}"
        )
    checkpoint = checkpoints[0]
    config.checkpoint.dir = str(checkpoint.parent)
    config.checkpoint.name = checkpoint.name
    return test_task.run(config, output_dir=output_dir)


@hydra.main(version_base=None, config_path="../configs", config_name="drop_in_task")
def main(config: DictConfig) -> None:
    """Evaluate a configured scorer with the matching dense checkpoint."""
    run(config)


if __name__ == "__main__":
    main()
