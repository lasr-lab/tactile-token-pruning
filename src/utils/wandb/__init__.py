"""Optional Weights & Biases initialization helpers."""

from collections.abc import Mapping
from typing import Any, Protocol


class WandbRun(Protocol):
    """Minimal interface accepted by the trainer."""

    def log(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int | None = None,
    ) -> Any: ...


def init_wandb(
    config: Mapping[str, Any],
    *,
    run_config: Mapping[str, Any] | None = None,
) -> WandbRun:
    """Initialize a W&B run from the repository's Hydra W&B config."""
    import wandb

    return wandb.init(
        project=config["project"],
        name=config["name"],
        entity=config.get("entity"),
        dir=config.get("save_dir"),
        tags=config.get("tags"),
        group=config.get("group"),
        notes=config.get("notes"),
        mode=config.get("mode"),
        config=run_config,
        settings={"disable_git": True},
    )


__all__ = ["WandbRun", "init_wandb"]
