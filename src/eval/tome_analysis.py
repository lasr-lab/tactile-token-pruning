"""Join seed-aggregated pruning/ToMe results to saved per-prediction FLOPs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.eval.analysis import ExperimentSummary


FlopKey = str | tuple[str, str]


@dataclass(frozen=True)
class FlopPoint:
    summary: ExperimentSummary
    method: str
    r: int | None
    case_key: str
    gflops: float


def sweep_parameter(summary: ExperimentSummary) -> float:
    """Read the numeric sweep control from a canonical variant; anchors use zero."""
    variant, separator, reduction = summary.variant.partition("_tome_r")
    if separator:
        return float(reduction)
    if summary.scorer_key in {"dense", "otsu"}:
        return 0.0
    marker = {
        "brightness_saturation": "_prune",
        "biased_otsu": "_alpha",
        "otsu_beta": "_beta",
    }[summary.scorer_key]
    return float(variant.rpartition(marker)[2].removesuffix("pct"))


def load_flop_results(
    paths: Mapping[FlopKey, str | Path],
) -> dict[FlopKey, dict[str, Any]]:
    """Load task files or exact (task, scorer variant) files; warn if unavailable."""
    results = {}
    for identity, path in paths.items():
        task_name = identity[0] if isinstance(identity, tuple) else identity
        try:
            result = json.loads(Path(path).read_text())
        except FileNotFoundError:
            print(f"WARNING: {identity} is missing FLOP results at {path}; skipping file.")
            continue
        if result["task"] != task_name:
            raise ValueError(f"{path} contains task {result['task']!r}, expected {task_name!r}")
        if isinstance(identity, tuple):
            variant = result["config"]["scorer"]["run_name"]
            if variant != identity[1]:
                raise ValueError(
                    f"{path} contains scorer variant {variant!r}, expected {identity[1]!r}"
                )
        results[identity] = result
    return results


def match_flop_results(
    summaries: Sequence[ExperimentSummary],
    flops_by_task: Mapping[FlopKey, Mapping[str, Any]],
) -> list[FlopPoint]:
    """Match exact scorer/reduction identities without rescaling prediction FLOPs.

    Task-only files retain the original Otsu/Dense convention. Other scorers
    require their own (task, scorer variant) file, whose standalone case is ttp.
    """
    methods = {
        ("dense", "dense"): ("Dense", "dense"),
        ("otsu", "otsu_mean_gray"): ("TTP", "ttp"),
    }
    scorer_methods = {"biased_otsu": "Biased TTP", "brightness_saturation": "Ruan et al."}
    points = []
    for summary in summaries:
        variant, separator, reduction = summary.variant.partition("_tome_r")
        scorer_identity = (summary.scorer_key, variant)
        if summary.scorer_key in scorer_methods:
            method, case_key = scorer_methods[summary.scorer_key], "ttp"
            result = flops_by_task.get((summary.task_name, variant))
        else:
            method, case_key = methods[scorer_identity]
            result = flops_by_task.get(
                (summary.task_name, "otsu_mean_gray"), flops_by_task.get(summary.task_name),
            )
            # Dense costs come from the Otsu artifact's unpruned case.
            scorer_identity = ("otsu", "otsu_mean_gray")
        r = int(reduction) if separator else None
        if r is not None:
            method += " + ToMe"
            case_key += f"_tome_r{r}"
        if result is not None:
            if summary.scorer_key in scorer_methods or "config" in result:
                scorer = result["config"]["scorer"]
                if (scorer["name"], scorer["run_name"]) != scorer_identity:
                    raise ValueError(
                        f"{summary.task_name} FLOP scorer "
                        f"{(scorer['name'], scorer['run_name'])} does not match {scorer_identity}"
                    )
            model = result["model"]
            if (
                model["name"] != summary.model_name
                or model["patch_count"] != summary.patch_count
            ):
                raise ValueError(
                    f"{summary.task_name} FLOP model {model['name']} with "
                    f"{model['patch_count']} patches does not match "
                    f"{summary.model_name} with {summary.patch_count} patches"
                )
        cases = result.get("cases", {}) if result is not None else {}
        gflops = cases.get(case_key, {}).get("mean_gflops_per_prediction")
        if gflops is None:
            print(
                f"WARNING: {summary.task_name}/{variant}/{case_key} has no mean GFLOPs "
                "per prediction; skipping point."
            )
            continue
        points.append(FlopPoint(summary, method, r, case_key, float(gflops)))
    return points
