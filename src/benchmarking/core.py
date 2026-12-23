"""Model construction, timing, and aggregation for batch-one benchmarks."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.algorithm.scoring import (
    BrightnessSaturationMasking,
    PairwiseOr,
    Random,
    ScoringFunction,
)
from src.algorithm.tome import apply_tome_patch
from src.benchmarking.models import SequentialFeelingOfSuccessClassifier
from src.model.anytouch import ANYTOUCH_MODEL_NAME
from src.model.vit import create_tactile_pruned_vit

_MODEL_LABELS = {
    "vit_tiny_patch16_224": "vit_tiny",
    "vit_small_patch16_224": "vit_small",
    "vit_base_patch16_224": "vit_base",
    "vit_large_patch16_224": "vit_large",
    ANYTOUCH_MODEL_NAME: "anytouch",
}


def model_label(model_name: str) -> str:
    """Return the safe result label for a supported table architecture."""
    try:
        return _MODEL_LABELS[model_name]
    except KeyError as error:
        raise ValueError(
            f"unsupported benchmark model {model_name!r}; expected one of "
            + ", ".join(_MODEL_LABELS)
        ) from error


def build_scorer(config: DictConfig) -> ScoringFunction:
    """Instantiate the configured scorer with the established pose adaptation."""
    scorer = instantiate(config.scorer.instance)
    if config.data.paired_frames and not isinstance(
        scorer,
        (BrightnessSaturationMasking, Random),
    ):
        return PairwiseOr(scorer)
    return scorer


def build_model(
    config: DictConfig,
    scorer: ScoringFunction | None = None,
) -> torch.nn.Module:
    """Construct a tactile ViT with the task's benchmark execution adapter."""
    tome_r: int | None = None
    if bool(config.tome.enabled):
        if str(config.scorer.name) != "dense":
            raise ValueError(
                "ToMe is only supported with scorer=dense; TTP + ToMe is not supported"
            )
        configured_r = config.tome.r
        if (
            isinstance(configured_r, bool)
            or not isinstance(configured_r, int)
            or configured_r < 0
        ):
            raise ValueError("tome.r must be a non-negative integer")
        tome_r = configured_r
    scorer = build_scorer(config) if scorer is None else scorer
    model_kwargs = OmegaConf.to_container(config.model.kwargs, resolve=True)
    assert isinstance(model_kwargs, dict)
    if isinstance(model_kwargs.get("img_size"), list):
        model_kwargs["img_size"] = tuple(model_kwargs["img_size"])
    is_feel = config.task.name == "feeling_of_success"
    if is_feel:
        model_kwargs["num_classes"] = 0
    model = create_tactile_pruned_vit(
        str(config.model.name),
        scorer,
        pretrained=bool(config.model.pretrained),
        pretrained_normalization=bool(config.model.pretrained_normalization),
        use_positional_embeddings=bool(config.model.use_positional_embeddings),
        input_value_range=tuple(config.preprocessing.value_range),
        **model_kwargs,
    )
    if tome_r is not None:
        model = apply_tome_patch(model)
        model.r = tome_r
    return SequentialFeelingOfSuccessClassifier(model) if is_feel else model


def load_fabric_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path) -> None:
    """Strict-load a Fabric task checkpoint, removing its task wrapper prefix."""
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, Mapping) or not isinstance(
        checkpoint.get("model"), Mapping
    ):
        raise ValueError("checkpoint must contain a 'model' state mapping")
    wrapped_state = checkpoint["model"]
    prefix = "model."
    unwrapped_state: dict[str, Any] = {}
    for key, value in wrapped_state.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            raise ValueError("every checkpoint model key must start with 'model.'")
        unwrapped_state[key[len(prefix) :]] = value
    model.load_state_dict(unwrapped_state, strict=True)


def token_counts_per_view(model: torch.nn.Module) -> tuple[list[int], list[int]]:
    """Read processed non-prefix tokens and retained patches after timing."""
    views = (
        model.view_pruning_info
        if isinstance(model, SequentialFeelingOfSuccessClassifier)
        else [model._tactile_pruning_info]
    )
    prefix_count = int(model.num_prefix_tokens)
    processed_tokens = [
        int(info["token_mask"][0, prefix_count:].sum().item()) for info in views
    ]
    kept_patches = [int(info["patch_mask"][0].sum().item()) for info in views]
    return processed_tokens, kept_patches


def token_counts(model: torch.nn.Module) -> tuple[int, int]:
    """Return per-sample counts, summing both views for a FEEL grasp."""
    processed_tokens, kept_patches = token_counts_per_view(model)
    return sum(processed_tokens), sum(kept_patches)


def benchmark_item(
    model: torch.nn.Module,
    item: Mapping[str, Any],
    device: torch.device,
    *,
    warmup_passes: int,
    repetitions: int,
    synchronize: Callable[[], None] = torch.cuda.synchronize,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Benchmark one preprocessed item with transfers outside timed intervals."""
    if warmup_passes < 0:
        raise ValueError("warmup_passes must be non-negative")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")

    sample = item["sample"].unsqueeze(0).to(device)
    reference = item["reference"].unsqueeze(0).to(device)
    scoring_sample = item.get("scoring_sample")
    if scoring_sample is not None:
        scoring_sample = scoring_sample.unsqueeze(0).to(device)

    def forward() -> torch.Tensor:
        if scoring_sample is None:
            return model(sample, reference=reference)
        return model(
            sample,
            reference=reference,
            scoring_sample=scoring_sample,
        )

    model.eval()
    passes: list[dict[str, Any]] = []
    prediction_tensor: torch.Tensor | None = None
    # Complete the batch-of-one transfer before any warm-up or recorded pass.
    synchronize()
    with torch.inference_mode():
        for _ in range(warmup_passes):
            forward()
        for _ in range(repetitions):
            synchronize()
            start = clock()
            prediction_tensor = forward()
            synchronize()
            elapsed_ms = (clock() - start) * 1000.0
            processed_tokens, kept_patches = token_counts_per_view(model)
            record: dict[str, Any] = {
                "latency_ms": elapsed_ms,
                "processed_tokens": sum(processed_tokens),
                "kept_patches": sum(kept_patches),
            }
            if isinstance(model, SequentialFeelingOfSuccessClassifier):
                record["processed_tokens_per_view"] = processed_tokens
                record["kept_patches_per_view"] = kept_patches
            passes.append(record)

    assert prediction_tensor is not None
    target_tensor = item["label"]
    if target_tensor.ndim == 0:
        target: int | list[float] = int(target_tensor.item())
        prediction: int | list[float] = int(
            prediction_tensor.argmax(dim=1)[0].item()
        )
    else:
        target = [float(value) for value in target_tensor.tolist()]
        prediction = [
            float(value) for value in prediction_tensor[0].detach().cpu().tolist()
        ]
    return {
        "sample_id": str(item["sample_id"]),
        "target": target,
        "prediction": prediction,
        "passes": passes,
    }


def aggregate_results(
    samples: Sequence[Mapping[str, Any]],
    task_type: str,
) -> dict[str, Any]:
    """Aggregate per-item pass medians and the configured task metric."""
    if not samples:
        raise ValueError("cannot aggregate an empty benchmark")

    sample_medians: list[dict[str, Any]] = []
    latency_medians: list[float] = []
    processed_token_medians: list[float] = []
    kept_patch_medians: list[float] = []
    for sample in samples:
        passes = sample["passes"]
        latency_median = float(
            statistics.median(float(record["latency_ms"]) for record in passes)
        )
        processed_token_median = float(
            statistics.median(int(record["processed_tokens"]) for record in passes)
        )
        kept_patch_median = float(
            statistics.median(int(record["kept_patches"]) for record in passes)
        )
        latency_medians.append(latency_median)
        processed_token_medians.append(processed_token_median)
        kept_patch_medians.append(kept_patch_median)
        sample_medians.append(
            {
                "sample_id": str(sample["sample_id"]),
                "latency_ms": latency_median,
                "processed_tokens": processed_token_median,
                "kept_patches": kept_patch_median,
            }
        )
        if "processed_tokens_per_view" in passes[0]:
            for key in ("processed_tokens_per_view", "kept_patches_per_view"):
                sample_medians[-1][key] = [
                    float(statistics.median(view_counts))
                    for view_counts in zip(*(record[key] for record in passes))
                ]

    ordered_latencies = sorted(latency_medians)
    percentile_rank = 0.95 * (len(ordered_latencies) - 1)
    lower_index = math.floor(percentile_rank)
    upper_index = math.ceil(percentile_rank)
    fraction = percentile_rank - lower_index
    p95 = ordered_latencies[lower_index] + fraction * (
        ordered_latencies[upper_index] - ordered_latencies[lower_index]
    )

    if task_type == "classification":
        correct = sum(
            int(sample["prediction"] == sample["target"]) for sample in samples
        )
        metrics = {"accuracy": correct / len(samples)}
    elif task_type in {"pose", "force"}:
        squared_errors: list[float] = []
        for sample in samples:
            prediction = sample["prediction"]
            target = sample["target"]
            squared_errors.extend(
                (float(predicted) - float(expected)) ** 2
                for predicted, expected in zip(prediction, target)
            )
        metrics = {"rmse": math.sqrt(statistics.fmean(squared_errors))}
    else:
        raise ValueError(f"unsupported benchmark task type: {task_type!r}")

    results = {
        "sample_count": len(samples),
        "sample_medians": sample_medians,
        "latency_ms": {
            "mean": statistics.fmean(latency_medians),
            "population_std": statistics.pstdev(latency_medians),
            "p95": p95,
        },
        "average_processed_tokens": statistics.fmean(processed_token_medians),
        "average_kept_patches": statistics.fmean(kept_patch_medians),
        "metrics": metrics,
    }
    if "processed_tokens_per_view" in sample_medians[0]:
        for key in ("processed_tokens_per_view", "kept_patches_per_view"):
            results[f"average_{key}"] = [
                statistics.fmean(view_counts)
                for view_counts in zip(*(record[key] for record in sample_medians))
            ]
    return results
