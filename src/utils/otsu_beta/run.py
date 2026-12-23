"""Fit beta budgets using the configured task's production test-data scores."""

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

from src.algorithm.scoring import OtsuBeta, PairwiseOr
from src.model.sitr import flatten_sitr_pose_pair
from src.task_runtime import (
    build_dataloader,
    build_scorer,
    build_sensor_datasets,
    build_task,
    concatenate_sensor_datasets,
)
from src.utils.otsu_beta.calibration import BetaCalibrationResult, calibrate_betas


def collect_scores(
    batches: Iterable[Mapping[str, torch.Tensor]],
    scorer: OtsuBeta | PairwiseOr,
    *,
    patch_size: int,
    separate_pose_frames: bool = False,
) -> torch.Tensor:
    """Collect (samples, endpoints, patches), retaining pose endpoints until masking."""
    paired = isinstance(scorer, PairwiseOr)
    base = scorer.base if paired else scorer
    if not isinstance(base, OtsuBeta):
        raise TypeError("Otsu beta calibration requires OtsuBeta")
    endpoints = 2 if paired else 1
    score_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in batches:
            sample = batch.get("scoring_sample", batch["sample"])
            reference = batch["reference"]
            if paired or separate_pose_frames:
                sample, reference = flatten_sitr_pose_pair(sample, reference)
            elif sample.ndim == 5:
                # FEEL's two views each have their own before-contact reference.
                sample = sample.flatten(0, 1)
                reference = reference.flatten(0, 1)
            scores = base.score(sample, reference, patch_size)
            score_batches.append(scores.reshape(-1, endpoints, scores.shape[-1]).cpu())
    return torch.cat(score_batches)


def calibrate_config(config: DictConfig) -> BetaCalibrationResult:
    """Collect test scores with the same view/endpoint grouping used in evaluation."""
    scorer = build_scorer(config)
    task = build_task(config, scorer)
    patch_size = int(task.model._tactile_patch_size)
    del task
    # Use the test split's unlabeled patch scores so the few evaluated beta points
    # land at the same mean token budgets as the percentage sweeps (no labels used).
    selection = config.data.test
    datasets = build_sensor_datasets(
        config, str(selection.split), selection.sample_index_range, augment=False,
    )
    loader = build_dataloader(
        concatenate_sensor_datasets(datasets), config.loader,
        shuffle=False, seed=int(config.seed),
    )
    scores = collect_scores(
        loader, scorer, patch_size=patch_size,
        separate_pose_frames=(
            config.task.task_type == "pose"
            and bool(config.data.paired_frames)
            and bool(config.model.get("separate_pose_frames", False))
        ),
    )
    return calibrate_betas(scores)


def format_report(config: DictConfig, result: BetaCalibrationResult) -> str:
    """Emit fitted budgets, achieved counts, and the unchanged Otsu anchor."""
    betas = [row.beta for row in result.calibrations]
    betas.insert(3, 0.0)
    lines = [
        f"task={config.task.name} split={config.data.test.split} "
        f"aggregation={config.scorer.aggregation} seed={config.seed} "
        f"samples={result.sample_count} patch_tokens={result.patch_count}",
        "grid_order=(99% 95% 90% otsu 50% 20%)",
        f"{str(config.task.name).upper()}_OTSU_BETAS=("
        + " ".join(repr(beta) for beta in betas) + ")",
        f"otsu_sanity beta=0.0 mean_pruned_tokens={result.beta_zero_mean_pruned_tokens!r}",
    ]
    for row in result.calibrations:
        lines.append(
            f"percentage={row.percentage!r} beta={row.beta!r} "
            f"target_mean_pruned_tokens={row.target_mean_pruned_tokens!r} "
            f"achieved_mean_pruned_tokens={row.achieved_mean_pruned_tokens!r} "
            f"exact={str(row.exact).lower()}"
        )
    return "\n".join(lines)


def main() -> None:
    """Calibrate a configured task and save reports with config and code provenance."""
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
        config = compose(config_name="test_task", overrides=[
            "loader.num_workers=0", "loader.persistent_workers=false",
            "loader.pin_memory=false", "wandb.enabled=false", "wandb.save_dir=null",
            *arguments.overrides,
            f"task={arguments.task}", "scorer=otsu_beta", "scorer.beta=0.0",
            "model.pretrained=false", "data.cache=false", "loader.drop_last=false",
        ])
    torch.manual_seed(int(config.seed))
    result = calibrate_config(config)
    report = format_report(config, result)
    betas = [row.beta for row in result.calibrations]
    betas.insert(3, 0.0)
    metadata = {
        **asdict(result),
        "task": str(config.task.name),
        "beta_grid": betas,
        "grid_order": [99, 95, 90, "otsu", 50, 20],
        "count_unit": "pruned patches per OR-combined pose grid or independent frame/view",
        "config": OmegaConf.to_container(config, resolve=True),
        "torch_version": str(torch.__version__),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "threads": arguments.threads,
        "code_sha256": {
            name: hashlib.sha256(
                files("src").joinpath(name.removeprefix("src/")).read_bytes()
            ).hexdigest()
            for name in (
                "src/algorithm/scoring.py",
                "src/utils/otsu_beta/calibration.py",
                "src/utils/otsu_beta/run.py",
                "src/task_runtime.py",
                "src/data/sitr_dataloaders.py",
                "src/data/faf_dataloaders.py",
                "src/data/feeling_of_success_dataloaders.py",
                "src/model/sitr.py",
            )
        },
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "report.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (arguments.output_dir / "report.txt").write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
