"""Load selected evaluation runs and aggregate their saved metrics."""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import timm
from timm.models.vision_transformer import VisionTransformer

from src.model.anytouch import ANYTOUCH_MODEL_NAME, create_anytouch_vit


_TASK_METRICS = {"classification": "accuracy", "pose": "rmse", "force": "rmse"}
_TRAINING_REGIME_DIRECTORIES = {
    "pretrain": "tpp-pretrained",
    "scratch": "no-pretrain",
}


def select_training_regimes(pretrain: str | list[str]) -> tuple[str, ...]:
    """Select pretrained, scratch, or both without mixing their results."""
    if isinstance(pretrain, str):
        selected = (pretrain,)
    elif isinstance(pretrain, list):
        selected = tuple(pretrain)
    else:
        raise ValueError("pretrain must be 'pretrain', 'scratch', or a list containing both")
    unknown = [item for item in selected if item not in _TRAINING_REGIME_DIRECTORIES]
    if unknown:
        raise ValueError(f"unknown pretrain value(s): {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("pretrain contains repeated values")
    if isinstance(pretrain, list) and set(selected) != set(_TRAINING_REGIME_DIRECTORIES):
        raise ValueError("a pretrain list must contain both 'pretrain' and 'scratch'")
    return selected


@dataclass(frozen=True)
class RunArtifact:
    seed: int
    run_dir: Path
    config: Mapping[str, Any]
    metrics: Mapping[str, float]
    task_type: str
    metric_name: str
    task_name: str
    model_name: str
    scorer_key: str
    variant: str
    run_kind: str


@dataclass(frozen=True)
class VitTokenSpec:
    patch_count: int
    num_prefix_tokens: int


@dataclass(frozen=True)
class ExperimentSummary:
    task_name: str
    model_name: str
    scorer_key: str
    variant: str
    scorer_label: str
    task_type: str
    metric_name: str
    seeds: tuple[int, ...]
    patch_count: int
    metric_mean: float
    metric_std: float
    transformer_tokens_mean: float
    transformer_tokens_std: float
    semantic_kept_patches_mean: float
    semantic_kept_patches_std: float
    run_kind: str


@dataclass(frozen=True)
class DropInComparison:
    task_name: str
    scorer_key: str
    variant: str
    normal_metric: float
    drop_in_metric: float
    metric_delta: float
    normal_tokens: float
    drop_in_tokens: float


def _identity(config: Mapping[str, Any]) -> tuple[str, str, str, str]:
    task = config["task"]
    model = config["model"]
    scorer = config["scorer"]
    variant = str(scorer["run_name"])
    tome = config.get("tome", {})
    if tome.get("enabled", False):
        variant += f"_tome_r{tome['r']}"
    return (
        str(task["name"]),
        str(model["name"]),
        str(scorer["name"]),
        variant,
    )


def load_run_artifacts(
    output_root: str | Path,
    *,
    evaluation_split: Literal["validation", "test"] = "test",
    run_kind: Literal["train", "drop_in"] = "train",
    training_regime: Literal["pretrain", "scratch"] | None = "pretrain",
    allow_empty: bool = False,
    config_filter: Callable[[Mapping[str, Any]], bool] | None = None,
    seeds: Sequence[int] | None = (41, 42, 43),
) -> list[RunArtifact]:
    """Filter configs before reading metrics, warning and skipping incomplete runs.

    Empty results require allow_empty; training_regime=None scans output_root directly.
    """

    discovery_root = Path(output_root)
    if training_regime is not None:
        if training_regime not in _TRAINING_REGIME_DIRECTORIES:
            raise ValueError(f"unknown training regime: {training_regime!r}")
        if run_kind == "train":
            discovery_root /= _TRAINING_REGIME_DIRECTORIES[training_regime]
        else:
            output_regime = "pretrained" if training_regime == "pretrain" else "scratch"
            discovery_root = discovery_root / "drop-in" / output_regime

    metadata_paths: list[Path] = []
    for experiment_dir in sorted(
        path for path in discovery_root.glob("*") if path.is_dir()
    ):
        run_dirs = sorted(
            path for path in experiment_dir.glob("20*") if path.is_dir()
        )
        if len(run_dirs) > 1:
            names = ", ".join(run_dir.name for run_dir in run_dirs)
            raise ValueError(
                f"{experiment_dir} has multiple timestamped runs: {names}"
            )
        if run_dirs:
            metadata_path = (
                run_dirs[0] / "run_metadata.json"
                if run_kind == "train"
                else run_dirs[0] / "test" / "run_metadata.json"
            )
            if metadata_path.is_file():
                metadata_paths.append(metadata_path)
    allowed_seeds = None if seeds is None else set(seeds)
    runs: list[RunArtifact] = []
    filename = f"{evaluation_split}_metrics.json"
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text())
        if allowed_seeds is not None and int(metadata["seed"]) not in allowed_seeds:
            continue
        config = metadata["config"]
        if config_filter is not None and not config_filter(config):
            continue
        identity = (*_identity(config), int(metadata["seed"]))
        run_dir = (
            metadata_path.parent
            if run_kind == "train"
            else metadata_path.parents[1]
        )
        metrics_path = run_dir / evaluation_split / filename
        try:
            raw_metrics = json.loads(metrics_path.read_text())
        except FileNotFoundError:
            print(
                f"WARNING: seed {identity[-1]} is missing {metrics_path}; skipping run."
            )
            continue
        task_type = str(config["task"]["task_type"])
        metric_name = _TASK_METRICS[task_type]
        missing_metrics = [
            name for name in (metric_name, "effective_pruned_tokens", "true_pruned_tokens")
            if name not in raw_metrics
        ]
        if missing_metrics:
            print(
                f"WARNING: seed {identity[-1]} is missing metric(s) "
                f"{', '.join(missing_metrics)} in {metrics_path}; skipping run."
            )
            continue
        runs.append(
            RunArtifact(
                seed=identity[-1],
                run_dir=run_dir,
                config=config,
                metrics={
                    metric_name: float(raw_metrics[metric_name]),
                    "effective_pruned_tokens": float(
                        raw_metrics["effective_pruned_tokens"]
                    ),
                    "true_pruned_tokens": float(raw_metrics["true_pruned_tokens"]),
                },
                task_type=task_type,
                metric_name=metric_name,
                task_name=identity[0],
                model_name=identity[1],
                scorer_key=identity[2],
                variant=identity[3],
                run_kind=run_kind,
            )
        )
    if not runs and not allow_empty:
        raise ValueError(f"no fresh {run_kind} runs found under {discovery_root}")
    return runs


def inspect_vit(config: Mapping[str, Any]) -> VitTokenSpec:
    model_config = config["model"]
    kwargs = dict(model_config["kwargs"])
    if isinstance(kwargs.get("img_size"), list):
        kwargs["img_size"] = tuple(kwargs["img_size"])
    if model_config["name"] == ANYTOUCH_MODEL_NAME:
        model = create_anytouch_vit(**kwargs)
    else:
        model = timm.create_model(model_config["name"], pretrained=False, **kwargs)
    if not isinstance(model, VisionTransformer):
        raise TypeError("Pareto analysis requires a timm VisionTransformer")
    return VitTokenSpec(
        patch_count=int(model.patch_embed.num_patches),
        num_prefix_tokens=int(model.num_prefix_tokens),
    )


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and sample deviation; one seed has no defined deviation."""
    return (
        statistics.fmean(values),
        statistics.stdev(values) if len(values) > 1 else float("nan"),
    )


def aggregate_experiments(
    runs: Sequence[RunArtifact],
    *,
    expected_seeds: Sequence[int] = (41, 42, 43),
    model_inspector: Callable[[Mapping[str, Any]], VitTokenSpec] = inspect_vit,
    include: Callable[[RunArtifact], bool] | None = None,
) -> list[ExperimentSummary]:
    """Aggregate available seeds, warning when expected seeds are missing."""
    grouped: dict[tuple[str, str, str, str, str], list[RunArtifact]] = {}
    for run in runs:
        if include is not None and not include(run):
            continue
        key = (
            run.task_name,
            run.model_name,
            run.scorer_key,
            run.variant,
            run.run_kind,
        )
        grouped.setdefault(key, []).append(run)

    summaries: list[ExperimentSummary] = []
    for key, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda run: run.seed)
        seeds = tuple(run.seed for run in ordered)
        if len(seeds) != len(set(seeds)) or not set(seeds).issubset(expected_seeds):
            raise ValueError(f"{key} has seeds {seeds}, expected {tuple(expected_seeds)}")
        missing_seeds = sorted(set(expected_seeds) - set(seeds))
        if missing_seeds:
            print(
                f"WARNING: {key} is missing seeds {tuple(missing_seeds)}; "
                f"aggregating {len(seeds)} available seed(s) {seeds}."
            )
        first = ordered[0]
        spec = model_inspector(first.config)
        scorer = first.config["scorer"]
        scorer_label = str(scorer["name"])
        if scorer_label == "otsu":
            scorer_label += f" ({scorer['aggregation']})"
        metrics = [run.metrics[run.metric_name] for run in ordered]
        transformer_tokens = [
            spec.num_prefix_tokens
            + spec.patch_count
            - run.metrics["effective_pruned_tokens"]
            for run in ordered
        ]
        kept_patches = [
            spec.patch_count - run.metrics["true_pruned_tokens"] for run in ordered
        ]
        metric_mean, metric_std = _mean_std(metrics)
        token_mean, token_std = _mean_std(transformer_tokens)
        kept_mean, kept_std = _mean_std(kept_patches)
        summaries.append(
            ExperimentSummary(
                task_name=first.task_name,
                model_name=first.model_name,
                scorer_key=first.scorer_key,
                variant=first.variant,
                scorer_label=scorer_label,
                task_type=first.task_type,
                metric_name=first.metric_name,
                seeds=seeds,
                patch_count=spec.patch_count,
                metric_mean=metric_mean,
                metric_std=metric_std,
                transformer_tokens_mean=token_mean,
                transformer_tokens_std=token_std,
                semantic_kept_patches_mean=kept_mean,
                semantic_kept_patches_std=kept_std,
                run_kind=first.run_kind,
            )
        )
    return summaries


def match_drop_in_summaries(
    normal: Sequence[ExperimentSummary],
    drop_in: Sequence[ExperimentSummary],
) -> list[DropInComparison]:
    normal_by_key = {
        (item.task_name, item.model_name, item.scorer_key, item.variant): item
        for item in normal
    }
    comparisons = []
    for item in drop_in:
        key = (item.task_name, item.model_name, item.scorer_key, item.variant)
        trained = normal_by_key[key]
        comparisons.append(
            DropInComparison(
                task_name=item.task_name,
                scorer_key=item.scorer_key,
                variant=item.variant,
                normal_metric=trained.metric_mean,
                drop_in_metric=item.metric_mean,
                metric_delta=item.metric_mean - trained.metric_mean,
                normal_tokens=trained.transformer_tokens_mean,
                drop_in_tokens=item.transformer_tokens_mean,
            )
        )
    return comparisons


__all__ = [
    "DropInComparison",
    "ExperimentSummary",
    "RunArtifact",
    "VitTokenSpec",
    "aggregate_experiments",
    "inspect_vit",
    "load_run_artifacts",
    "match_drop_in_summaries",
    "select_training_regimes",
]
