"""Fit Otsu-relative budgets to percentage-based pruning counts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from src.algorithm.scoring import _otsu_beta_keep_counts, _otsu_mask


@dataclass(frozen=True)
class BetaCalibration:
    """One fitted beta with its requested and measured pruning counts."""

    percentage: float
    beta: float
    target_mean_pruned_tokens: float
    achieved_mean_pruned_tokens: float
    exact: bool


@dataclass(frozen=True)
class BetaCalibrationResult:
    """Calibrations and ordinary Otsu measurement for the selected population."""

    sample_count: int
    patch_count: int
    beta_zero_mean_pruned_tokens: float
    calibrations: tuple[BetaCalibration, ...]


def calibrate_betas(
    scores: torch.Tensor,
    percentages: Sequence[float] = (99.0, 95.0, 90.0, 50.0, 20.0),
) -> BetaCalibrationResult:
    """Fit mean floor-percentage counts with production budget rounding.

    Scores are float32 ``(samples, endpoints, patches)``. Pose retains a patch
    when either endpoint retains it; independent frames/views have one endpoint.
    Equal errors favor fewer pruned patches. Beta zero is measured separately
    as the unchanged Otsu baseline.
    """
    if scores.dtype != torch.float32:
        raise TypeError("beta calibration requires float32 patch scores")
    scores = scores.detach().cpu()
    sample_count, endpoint_count, patch_count = scores.shape
    masks = _otsu_mask(scores.flatten(0, 1)).reshape(scores.shape)
    keep_counts = masks.sum(dim=2, keepdim=True)
    beta_zero_count = int((~masks.bool().any(dim=1)).sum().item())

    if endpoint_count == 1:
        # Independent frames only need Otsu counts, not spatial patch ranks.
        keep_counts, frequencies = keep_counts.unique(return_counts=True)

        def count_pruned(beta: float) -> int:
            counts = _otsu_beta_keep_counts(keep_counts, patch_count, beta)
            return int(((patch_count - counts).long() * frequencies).sum().item())

    else:
        # Changing endpoint budgets changes their overlap; retain aligned ranks.
        order = scores.argsort(dim=2, descending=True, stable=True)
        ranks = order.argsort(dim=2)

        def count_pruned(beta: float) -> int:
            counts = _otsu_beta_keep_counts(keep_counts, patch_count, beta)
            return int((ranks >= counts).all(dim=1).sum().item())

    calibrations: list[BetaCalibration] = []
    for value in percentages:
        percentage = float(value)
        if not 0 <= percentage <= 100:
            raise ValueError("prune percentage must be between 0 and 100")
        target_per_sample = math.floor(percentage * patch_count / 100)
        target_count = sample_count * target_per_sample
        low, high = -1.0, 1.0
        low_count, high_count = count_pruned(low), count_pruned(high)
        if target_count <= low_count:
            beta, selected_count = low, low_count
        elif target_count >= high_count:
            beta, selected_count = high, high_count
        else:
            while True:
                midpoint = (low + high) / 2
                # Keep Python beta arithmetic distinct from float32 tensor math:
                # production computes (1 - beta) before multiplying keep counts.
                if midpoint == low or midpoint == high:
                    break
                count = count_pruned(midpoint)
                if count < target_count:
                    low, low_count = midpoint, count
                else:
                    high, high_count = midpoint, count
            if target_count - low_count <= high_count - target_count:
                beta, selected_count = low, low_count
            else:
                beta, selected_count = high, high_count
        calibrations.append(BetaCalibration(
            percentage=percentage,
            beta=beta,
            target_mean_pruned_tokens=float(target_per_sample),
            achieved_mean_pruned_tokens=selected_count / sample_count,
            exact=selected_count == target_count,
        ))

    return BetaCalibrationResult(
        sample_count=sample_count,
        patch_count=patch_count,
        beta_zero_mean_pruned_tokens=beta_zero_count / sample_count,
        calibrations=tuple(calibrations),
    )
