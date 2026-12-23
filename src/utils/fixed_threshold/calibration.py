"""Fit global fixed thresholds to the percentage baselines' mean pruning budgets."""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ThresholdCalibration:
    """One global threshold and its aggregate pruning outcome."""

    percentage: float
    threshold: float
    target_mean_pruned_tokens: float
    achieved_mean_pruned_tokens: float
    exact: bool
    scores_equal_threshold: int
    blocking_tie_score: float | None
    blocking_tie_count: int
    lower_attainable_mean_pruned_tokens: float
    upper_attainable_mean_pruned_tokens: float


@dataclass(frozen=True)
class CalibrationReport:
    """Metadata and calibrated thresholds for one task test split."""

    task: str
    split: str
    aggregation: str
    sample_count: int
    patch_count: int
    otsu_pruned_tokens: int
    percentages: tuple[float, ...]
    calibrations: tuple[ThresholdCalibration, ...]


def percentage_grid(
    otsu_pruned_tokens: int,
    patch_count: int,
) -> tuple[float, ...]:
    """Replace 80% with a float that floors to the supplied Otsu anchor."""
    if not 0 <= otsu_pruned_tokens <= patch_count:
        raise ValueError("Otsu pruned-token anchor must be within the patch grid")

    percentage = otsu_pruned_tokens * 100.0 / patch_count
    runtime_count = math.floor(percentage * patch_count / 100)
    while runtime_count != otsu_pruned_tokens:
        direction = math.inf if runtime_count < otsu_pruned_tokens else -math.inf
        percentage = math.nextafter(percentage, direction)
        runtime_count = math.floor(percentage * patch_count / 100)
    return (99.0, 95.0, 90.0, percentage, 50.0, 20.0)


def calibrate_thresholds(
    scores: torch.Tensor,
    percentages: Sequence[float],
) -> tuple[ThresholdCalibration, ...]:
    """Choose nearest attainable global thresholds under ``score >= threshold``."""
    sample_count, patch_count = scores.shape
    sorted_scores = scores.detach().cpu().flatten().sort().values
    unique_scores, tie_counts = torch.unique_consecutive(
        sorted_scores,
        return_counts=True,
    )
    attainable_counts_tensor = torch.cat(
        (
            torch.zeros(1, dtype=torch.long),
            tie_counts.cumsum(dim=0),
        )
    )
    attainable_counts = [int(value) for value in attainable_counts_tensor]
    above_maximum = torch.nextafter(
        unique_scores[-1],
        torch.full_like(unique_scores[-1], math.inf),
    )
    thresholds = torch.cat((unique_scores, above_maximum.reshape(1)))

    calibrations: list[ThresholdCalibration] = []
    for percentage_value in percentages:
        percentage = float(percentage_value)
        if not 0 <= percentage <= 100:
            raise ValueError("prune percentage must be between 0 and 100")
        target_per_sample = math.floor(percentage * patch_count / 100)
        target_count = sample_count * target_per_sample
        upper_index = bisect.bisect_left(attainable_counts, target_count)
        exact = attainable_counts[upper_index] == target_count

        if exact:
            selected_index = upper_index
            lower_count = upper_count = target_count
            blocking_tie_score = None
            blocking_tie_count = 0
        else:
            lower_index = upper_index - 1
            lower_count = attainable_counts[lower_index]
            upper_count = attainable_counts[upper_index]
            selected_index = (
                lower_index
                if target_count - lower_count <= upper_count - target_count
                else upper_index
            )
            blocking_tie_score = float(unique_scores[lower_index])
            blocking_tie_count = int(tie_counts[lower_index])

        selected_count = attainable_counts[selected_index]
        scores_equal_threshold = (
            int(tie_counts[selected_index])
            if selected_index < unique_scores.numel()
            else 0
        )
        calibrations.append(
            ThresholdCalibration(
                percentage=percentage,
                threshold=float(thresholds[selected_index]),
                target_mean_pruned_tokens=float(target_per_sample),
                achieved_mean_pruned_tokens=selected_count / sample_count,
                exact=exact,
                scores_equal_threshold=scores_equal_threshold,
                blocking_tie_score=blocking_tie_score,
                blocking_tie_count=blocking_tie_count,
                lower_attainable_mean_pruned_tokens=lower_count / sample_count,
                upper_attainable_mean_pruned_tokens=upper_count / sample_count,
            )
        )
    return tuple(calibrations)


def format_calibration(calibration: ThresholdCalibration) -> str:
    """Format one auditable percentage-to-threshold mapping."""
    fields = [
        f"percentage={calibration.percentage!r}",
        f"threshold={calibration.threshold!r}",
        f"target_mean_pruned_tokens={calibration.target_mean_pruned_tokens!r}",
        f"achieved_mean_pruned_tokens={calibration.achieved_mean_pruned_tokens!r}",
        f"exact={str(calibration.exact).lower()}",
        f"scores_equal_threshold={calibration.scores_equal_threshold} (kept)",
    ]
    if not calibration.exact:
        fields.extend(
            (
                f"blocking_tie_score={calibration.blocking_tie_score!r}",
                f"blocking_tie_count={calibration.blocking_tie_count}",
                "attainable_mean_pruned_tokens="
                f"[{calibration.lower_attainable_mean_pruned_tokens!r}, "
                f"{calibration.upper_attainable_mean_pruned_tokens!r}]",
            )
        )
    return " ".join(fields)


def format_report(report: CalibrationReport) -> str:
    """Format shell-ready grids followed by auditable calibration details."""
    percentages = " ".join(
        str(int(value)) if value.is_integer() else repr(value)
        for value in report.percentages
    )
    thresholds = " ".join(
        repr(calibration.threshold) for calibration in report.calibrations
    )
    runtime_anchor = math.floor(
        report.percentages[3] * report.patch_count / 100
    )
    lines = [
        f"task={report.task} split={report.split} aggregation={report.aggregation} "
        f"samples={report.sample_count} patch_tokens={report.patch_count}",
        f"otsu_anchor={report.otsu_pruned_tokens}/{report.patch_count} "
        f"aligned_percentage={report.percentages[3]!r} "
        f"runtime_floored_pruned_tokens={runtime_anchor}",
        f"PERCENTAGES=({percentages})",
        f"FIXED_THRESHOLDS=({thresholds})",
    ]
    lines.extend(format_calibration(value) for value in report.calibrations)
    return "\n".join(lines)
