"""Calibrate a task's fixed thresholds using its configured evaluation dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import torch
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from src.algorithm.scoring import FixedThreshold, PairwiseOr
from src.task_runtime import (
    build_dataloader,
    build_scorer,
    build_sensor_datasets,
    build_task,
    concatenate_sensor_datasets,
)
from src.utils.fixed_threshold.calibration import (
    CalibrationReport,
    calibrate_thresholds,
    format_report,
    percentage_grid,
)

def score_batch(
    batch: Mapping[str, torch.Tensor],
    scorer: FixedThreshold,
    *,
    patch_size: int,
    paired_frames: bool,
) -> torch.Tensor:
    """Return production fixed-threshold scores for one task batch."""
    scoring_sample = batch.get("scoring_sample", batch["sample"])
    reference = batch["reference"]
    if scoring_sample.ndim == 5 and reference.ndim == 5:
        scoring_sample = scoring_sample.flatten(0, 1)
        reference = reference.flatten(0, 1)
    if paired_frames:
        initial, final = scoring_sample.split(3, dim=1)
        return torch.maximum(
            scorer.score(initial, reference, patch_size),
            scorer.score(final, reference, patch_size),
        )
    return scorer.score(scoring_sample, reference, patch_size)


def collect_scores(
    batches: Iterable[Mapping[str, torch.Tensor]],
    scorer: FixedThreshold,
    *,
    patch_size: int,
    paired_frames: bool,
) -> torch.Tensor:
    """Collect patch scores from a complete deterministic data loader."""
    score_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in batches:
            score_batches.append(
                score_batch(
                    batch,
                    scorer,
                    patch_size=patch_size,
                    paired_frames=paired_frames,
                ).cpu()
            )
    return torch.cat(score_batches)


def calibrate_config(config: DictConfig) -> CalibrationReport:
    """Calibrate the configured fixed scorer on the complete test split."""
    otsu_pruned_tokens, expected_patch_count = config.calibration.otsu_anchors[str(config.task.name)]
    configured_scorer = build_scorer(config)
    scorer = (
        configured_scorer.base
        if isinstance(configured_scorer, PairwiseOr)
        else configured_scorer
    )
    if not isinstance(scorer, FixedThreshold):
        raise TypeError("threshold calibration requires FixedThreshold")

    task = build_task(config, configured_scorer)
    patch_size = int(task.model._tactile_patch_size)
    del task

    # Use the test split's unlabeled patch scores so the few evaluated thresholds
    # land at the same mean token budgets as the percentage sweeps (no labels used).
    test_config = config.data.test
    sensor_datasets = build_sensor_datasets(
        config,
        str(test_config.split),
        test_config.sample_index_range,
        augment=False,
    )
    loader = build_dataloader(
        concatenate_sensor_datasets(sensor_datasets),
        config.loader,
        shuffle=False,
        seed=int(config.seed),
    )
    scores = collect_scores(
        loader,
        scorer,
        patch_size=patch_size,
        paired_frames=bool(config.data.paired_frames),
    )
    patch_count = scores.shape[1]
    if patch_count != expected_patch_count:
        raise ValueError(
            f"expected {expected_patch_count} patch tokens, got {patch_count}"
        )
    percentages = percentage_grid(otsu_pruned_tokens, expected_patch_count)
    return CalibrationReport(
        task=str(config.task.name),
        split=str(test_config.split),
        aggregation=scorer.aggregation,
        sample_count=scores.shape[0],
        patch_count=scores.shape[1],
        otsu_pruned_tokens=otsu_pruned_tokens,
        percentages=percentages,
        calibrations=calibrate_thresholds(scores, percentages),
    )


def main() -> None:
    """Calibrate one task and save its threshold grid, outcomes, and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(
        "object_sitr", "pose_sitr", "abs_pose", "force_faf", "feeling_of_success",
    ))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for paths, model, data, or loader")
    arguments = parser.parse_intermixed_args()
    torch.set_num_threads(arguments.threads)
    with initialize_config_module(version_base=None, config_module="configs"):
        config = compose(config_name="fixed_threshold", overrides=[
            "loader.num_workers=0", "loader.persistent_workers=false",
            "loader.pin_memory=false", "wandb.enabled=false", "wandb.save_dir=null",
            *arguments.overrides,
            f"task={arguments.task}", "scorer=fixed_threshold",
            "model.pretrained=false", "data.cache=false", "loader.drop_last=false",
        ])
    torch.manual_seed(int(config.seed))
    result = calibrate_config(config)
    report = format_report(result)
    metadata = {
        **asdict(result),
        "count_unit": "pruned patches per OR-combined pose grid or independent frame/view",
        "config": OmegaConf.to_container(config, resolve=True),
        "torch_version": str(torch.__version__),
        "threads": arguments.threads,
        "code_sha256": {
            name: hashlib.sha256(
                files("src").joinpath(name.removeprefix("src/")).read_bytes()
            ).hexdigest()
            for name in (
                "src/algorithm/scoring.py",
                "src/utils/fixed_threshold/calibration.py",
                "src/utils/fixed_threshold/run.py",
            )
        },
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "report.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (arguments.output_dir / "report.txt").write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
