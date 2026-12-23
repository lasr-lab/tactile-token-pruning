"""Reference-conditioned patch scoring for token pruning.

All scoring functions operate on raw image tensors before ViT patch embedding and
return binary masks in timm's row-major flattened patch order.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch

__all__ = [
    "AvgAllChannels",
    "BiasedOtsu",
    "BrightnessSaturationMasking",
    "ChannelMeanTopKMean",
    "FixedThreshold",
    "KeepAll",
    "Max",
    "ChannelMaxTopKMean",
    "Otsu",
    "OtsuBeta",
    "PairwiseOr",
    "Random",
    "ScoringFunction",
]


class ScoringFunction(ABC):
    """Callable interface for reference-conditioned binary patch masks."""

    def __init__(self, method: str, threshold: float) -> None:
        self.method = method
        self.threshold = float(threshold)

    @abstractmethod
    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        """Return a ``(B, N)`` mask where 0 prunes and 1 keeps a patch."""


class KeepAll(ScoringFunction):
    """Keep every patch as a dense ViT baseline."""

    def __init__(self) -> None:
        super().__init__("dense", threshold=0.0)

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        del reference
        patch_rows, patch_cols = _patch_grid(sample, patch_size)
        return torch.ones(
            sample.shape[0],
            patch_rows * patch_cols,
            dtype=torch.long,
            device=sample.device,
        )


class PairwiseOr(ScoringFunction):
    """Keep a patch when a base scorer keeps it in either RGB endpoint."""

    def __init__(self, base: ScoringFunction) -> None:
        super().__init__(f"pairwise_or_{base.method}", base.threshold)
        self.base = base

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        initial, final = sample.split(3, dim=1)
        initial_mask = self.base(initial, reference, patch_size)
        final_mask = self.base(final, reference, patch_size)
        return torch.logical_or(initial_mask, final_mask).to(dtype=torch.long)


class _ThresholdScoringFunction(ScoringFunction):
    """Scoring function that keeps patches with score >= threshold."""

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        scores = self.score(sample, reference, patch_size)
        return (scores >= self.threshold).to(dtype=torch.long)

    @abstractmethod
    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        """Return one scalar score for each flattened image patch."""


class Random(ScoringFunction):
    """Randomly prune a percentage of the runtime patch grid per sample."""

    def __init__(
        self,
        *,
        prune_percentage: float,
        threshold: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__("random", threshold)
        self.prune_percentage = float(prune_percentage)
        self.generator = generator

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        del reference
        patch_rows, patch_cols = _patch_grid(sample, patch_size)
        batch_size = sample.shape[0]
        patch_count = patch_rows * patch_cols
        prune_count = math.floor(self.prune_percentage * patch_count / 100)
        device = self.generator.device if self.generator is not None else sample.device
        random_scores = torch.rand(
            batch_size,
            patch_count,
            device=device,
            generator=self.generator,
        )
        prune_indices = random_scores.topk(
            prune_count,
            dim=1,
            largest=False,
        ).indices
        mask = torch.ones(batch_size, patch_count, device=device, dtype=torch.long)
        mask.scatter_(dim=1, index=prune_indices, value=0)
        return mask.to(device=sample.device)


class BrightnessSaturationMasking(ScoringFunction):
    """Keep a fixed percentage of patches with the highest brightness/saturation.

    ---

    "EFFICIENT VISUO-TACTILE LEARNING VIA FINE-GRAINED ALIGNMENT AND
    IMPORTANCE-AWARE TOKEN RETENTION" states only:

    "a simple yet effective Brightness–Saturation Masking method is introduced: each
    image patch is assigned a saliency score computed as the average of its normalized
    brightness and saturation, and low-scoring background patches are masked out"

    No code made available on request.
    """

    def __init__(self, *, prune_percentage: float) -> None:
        super().__init__("brightness_saturation", threshold=0.0)
        self.prune_percentage = float(prune_percentage)

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        scores = self.score(sample, reference, patch_size)
        patch_count = scores.shape[1]
        prune_count = math.floor(self.prune_percentage * patch_count / 100)
        keep_indices = scores.topk(
            patch_count - prune_count,
            dim=1,
            largest=True,
        ).indices
        mask = torch.zeros_like(scores, dtype=torch.long)
        mask.scatter_(dim=1, index=keep_indices, value=1)
        return mask

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        del reference
        _patch_grid(sample, patch_size)
        batch_size = sample.shape[0]
        saturation, brightness = _saturation_and_value(sample)
        pixel_scores = (brightness + saturation) / 2
        patches = pixel_scores.unfold(2, patch_size, patch_size).unfold(
            3,
            patch_size,
            patch_size,
        )
        patch_scores = patches.mean(dim=(-1, -2)).amax(dim=1)
        return patch_scores.reshape(batch_size, -1)


class _AggregatedDifferenceScoringFunction(_ThresholdScoringFunction):
    """Score patches with a validated RGB, grayscale, or HSV aggregation."""

    _AGGREGATIONS = {
        "mean_rgb",
        "mean_gray",
        "max_rgb",
        "mean_value",
        "mean_saturation",
        "max_value",
        "max_saturation",
        "mean_vs2",
        "max_vs2",
    }

    def __init__(
        self,
        method: str,
        threshold: float,
        *,
        aggregation: str,
    ) -> None:
        if aggregation not in self._AGGREGATIONS:
            raise ValueError(
                f"unsupported {type(self).__name__} aggregation: {aggregation!r}"
            )
        super().__init__(method, threshold)
        self.aggregation = aggregation

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        if self.aggregation.endswith("_rgb"):
            patch_values = _patch_values(sample, reference, patch_size)
        elif self.aggregation.endswith("_gray"):
            rgb_patch_values = _patch_values(sample, reference, patch_size)
            rgb_patch_values = rgb_patch_values.reshape(
                *rgb_patch_values.shape[:2],
                -1,
                3,
                rgb_patch_values.shape[-1],
            )
            patch_values = (
                0.299 * rgb_patch_values[:, :, :, 0]
                + 0.587 * rgb_patch_values[:, :, :, 1]
                + 0.114 * rgb_patch_values[:, :, :, 2]
            )
        else:
            sample_saturation, sample_value = _saturation_and_value(sample)
            reference_saturation, reference_value = _saturation_and_value(reference)
            if self.aggregation.endswith("_value"):
                sample_values, reference_values = sample_value, reference_value
            elif self.aggregation.endswith("_saturation"):
                sample_values = sample_saturation
                reference_values = reference_saturation
            else:
                sample_values = (sample_value + sample_saturation) / 2
                reference_values = (reference_value + reference_saturation) / 2
            patch_values = _patch_values(
                sample_values,
                reference_values,
                patch_size,
            )
        if self.aggregation.startswith("mean_"):
            return patch_values.mean(dim=(2, 3))
        return patch_values.amax(dim=(2, 3))


class Otsu(_AggregatedDifferenceScoringFunction):
    """Keep the high-score class from an exact per-sample Otsu split."""

    def __init__(self, *, aggregation: str = "mean_gray") -> None:
        super().__init__("otsu", threshold=0.0, aggregation=aggregation)

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        scores = self.score(sample, reference, patch_size)
        return _otsu_mask(scores)


# https://stackoverflow.com/questions/59773835/can-i-add-a-bias-to-otsu-thresholding-in-opencv
class BiasedOtsu(_AggregatedDifferenceScoringFunction):
    """Keep scores above alpha times each sample's exact Otsu threshold."""

    def __init__(self, *, alpha: float = 1.0, aggregation: str = "mean_gray") -> None:
        super().__init__("biased_otsu", threshold=0.0, aggregation=aggregation)
        self.alpha = float(alpha)

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        scores = self.score(sample, reference, patch_size)
        return _otsu_mask(scores, alpha=self.alpha)


class OtsuBeta(_AggregatedDifferenceScoringFunction):
    """Remove Otsu-kept patches (beta > 0) or restore rejected ones (beta < 0).

    Budgets round to nearest integer. Beta=zero returns the exact Otsu mask.
    """

    def __init__(self, *, beta: float = 0.0, aggregation: str = "mean_gray") -> None:
        super().__init__("otsu_beta", threshold=0.0, aggregation=aggregation)
        self.beta = float(beta)
        if not -1.0 <= self.beta <= 1.0:
            raise ValueError("beta must be between -1 and 1")

    def __call__(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        scores = self.score(sample, reference, patch_size)
        mask = _otsu_mask(scores)
        if self.beta == 0.0:
            return mask

        patch_count = scores.shape[1]
        keep_counts = _otsu_beta_keep_counts(mask.sum(dim=1, keepdim=True), patch_count, self.beta)
        order = scores.argsort(dim=1, descending=True, stable=True)
        ranked_mask = torch.arange(patch_count, device=scores.device) < keep_counts
        return mask.scatter_(dim=1, index=order, src=ranked_mask.to(dtype=torch.long))


class FixedThreshold(_AggregatedDifferenceScoringFunction):
    """Keep patches whose aggregated difference meets a fixed threshold."""

    def __init__(
        self,
        threshold: float,
        *,
        aggregation: str = "mean_gray",
    ) -> None:
        super().__init__("fixed_threshold", threshold, aggregation=aggregation)


class Max(_ThresholdScoringFunction):
    """Keep patches by their maximum absolute sample-reference difference."""

    def __init__(self, threshold: float) -> None:
        super().__init__("max", threshold)

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        return _patch_values(sample, reference, patch_size).amax(dim=(2, 3))


class AvgAllChannels(_ThresholdScoringFunction):
    """Keep patches by average absolute difference over channels and pixels."""

    def __init__(self, threshold: float) -> None:
        super().__init__("avg_all_channels", threshold)

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        return _patch_values(sample, reference, patch_size).mean(dim=(2, 3))


class ChannelMeanTopKMean(_ThresholdScoringFunction):
    """Keep patches by average of top-k channel-averaged pixel scores."""

    def __init__(self, threshold: float, *, top_k: int) -> None:
        super().__init__("avg_top_k", threshold)
        self.top_k = top_k

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        pixel_scores = _patch_values(sample, reference, patch_size).mean(dim=2)
        return pixel_scores.topk(self.top_k, dim=-1).values.mean(dim=-1)


class ChannelMaxTopKMean(_ThresholdScoringFunction):
    """Keep patches by average of top-k pixelwise channel-max scores."""

    def __init__(self, threshold: float, *, top_k: int) -> None:
        super().__init__("max_top_k", threshold)
        self.top_k = top_k

    def score(
        self,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        pixel_scores = _patch_values(sample, reference, patch_size).amax(dim=2)
        return pixel_scores.topk(self.top_k, dim=-1).values.mean(dim=-1)


def _otsu_thresholds(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each row's exact Otsu threshold and whether a valid split exists."""
    patch_count = scores.shape[1]
    if patch_count == 1:
        return scores, torch.zeros_like(scores, dtype=torch.bool)

    sorted_scores = scores.sort(dim=1).values
    # cumulative sum; scores: [0.1, 0.2, 0.8, 0.9] -> cumulative_scores: [0.1, 0.3, 1.1]  < length N-1
    cumulative_scores = sorted_scores.cumsum(dim=1)[:, :-1]
    low_counts = torch.arange(
        1,
        patch_count,
        dtype=scores.dtype,
        device=scores.device,
    ).unsqueeze(0) # construct N-1 splits (N=patch_count) [1,2,...,N-1]
    high_counts = patch_count - low_counts
    low_means = cumulative_scores / low_counts
    high_means = (sorted_scores.sum(dim=1, keepdim=True) - cumulative_scores) / (
        high_counts
    )
    between_class_variance = (
        low_counts * high_counts * (low_means - high_means).square()
    )
    valid_splits = sorted_scores[:, :-1] < sorted_scores[:, 1:]
    between_class_variance.masked_fill_(~valid_splits, -1.0)
    split_indices = between_class_variance.argmax(dim=1, keepdim=True)
    thresholds = sorted_scores.gather(dim=1, index=split_indices)
    return thresholds, valid_splits.any(dim=1, keepdim=True)


def _otsu_mask(scores: torch.Tensor, *, alpha: float = 1.0) -> torch.Tensor:
    """Apply scaled Otsu thresholds, keeping all patches without a valid split."""
    if scores.shape[1] == 1:
        return torch.ones_like(scores, dtype=torch.long)

    thresholds, valid_rows = _otsu_thresholds(scores)
    if alpha != 1.0:
        thresholds = alpha * thresholds
    masks = (scores > thresholds).to(dtype=torch.long)
    return torch.where(valid_rows, masks, 1)


def _otsu_beta_keep_counts(
    keep_counts: torch.Tensor, patch_count: int, beta: float,
) -> torch.Tensor:
    """Apply the same rounded Otsu-relative budget in scoring and calibration."""
    if beta >= 0:
        keep_counts = (1 - beta) * keep_counts
    else:
        keep_counts = keep_counts - beta * (patch_count - keep_counts)
    return keep_counts.round()


def _patch_grid(sample: torch.Tensor, patch_size: int) -> tuple[int, int]:
    """sample ``(B, C, H, W)`` -> patch grid ``(H / P, W / P)``."""
    height, width = sample.shape[-2:]
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"image shape {(height, width)} is not divisible by patch_size={patch_size}"
        )
    return height // patch_size, width // patch_size


def _patch_values(
    sample: torch.Tensor,
    reference: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """sample/reference ``(B, C, H, W)`` -> patches ``(B, N, C, P * P)``."""
    _patch_grid(sample, patch_size)
    difference = (
        sample.to(dtype=torch.float32) - reference.to(dtype=torch.float32)
    ).abs()
    patches = difference.unfold(2, patch_size, patch_size).unfold(
        3,
        patch_size,
        patch_size,
    )
    return patches.permute(0, 2, 3, 1, 4, 5).reshape(
        difference.shape[0],
        -1,
        difference.shape[1],
        patch_size * patch_size,
    )


def _saturation_and_value(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw RGB frame groups to normalized HSV saturation and value."""
    batch_size, _, height, width = image.shape
    rgb_frames = image.to(dtype=torch.float32).reshape(
        batch_size,
        -1,
        3,
        height,
        width,
    ) / 255.0
    value = rgb_frames.amax(dim=2)
    minimum = rgb_frames.amin(dim=2)
    saturation = torch.where(value > 0, (value - minimum) / value, 0.0)
    return saturation, value
