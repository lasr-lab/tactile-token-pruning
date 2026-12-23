"""Calibrate ToMe reductions against percentage-based FLOP budgets offline."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig
import torch

from src.eval.flops.compute import DEFAULT_INPUT_DIR, FullForwardProfiler
from src.utils.tome_calib import DEFAULT_OUTPUT_DIR
from src.utils.tome_calib.calibration import match_percentages


def run(config: DictConfig) -> dict[str, Any]:
    """Save per-task budget matches using only saved geometry and synthetic inputs."""
    torch.set_num_threads(int(config.num_threads))
    torch.manual_seed(int(config.seed))
    input_dir = Path(config.input_dir) if config.input_dir is not None else DEFAULT_INPUT_DIR
    result = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "model": str(config.model.name),
        "scorers": ["random", "brightness_saturation"],
        "accounting": "Registered forward GFLOPs per prediction; scorer overhead excluded",
        "tasks": {},
    }
    for task, percentages in config.prune_percentages.items():
        stem = f"{task}__otsu_mean_gray__patch{config.patch_size}__seed{config.seed}"
        metadata = json.loads((input_dir / f"{stem}.metadata.json").read_text())
        profiler = FullForwardProfiler(config, metadata)
        result["tasks"][task] = match_percentages(percentages, metadata["patch_count"], profiler)
        print(f"Matched {len(percentages)} pruning percentages for {task}")
    output = (
        Path(config.output_path) if config.output_path is not None
        else DEFAULT_OUTPUT_DIR / f"{config.model.name}__tome_r.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved ToMe calibration to {output}")
    return result


@hydra.main(
    version_base=None,
    config_path="pkg://configs",
    config_name="tome_calib",
)
def main(config: DictConfig) -> None:
    """Run with ``python -m src.utils.tome_calib``."""
    run(config)


if __name__ == "__main__":
    main()
