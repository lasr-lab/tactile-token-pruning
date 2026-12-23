"""Benchmark execution adapters that preserve task checkpoint parameters."""

from __future__ import annotations

import torch

from src.model.feeling_of_success import FeelingOfSuccessClassifier


class SequentialFeelingOfSuccessClassifier(FeelingOfSuccessClassifier):
    """Encode one grasp as two batch-one A/B calls and one fused prediction."""

    view_pruning_info: list[dict[str, torch.Tensor]]

    def forward(
        self,
        sample: torch.Tensor,
        *,
        reference: torch.Tensor,
        scoring_sample: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sample.shape[:2] != (1, 2):
            raise ValueError("the sequential FEEL benchmark expects one two-view grasp")
        self.view_pruning_info = []
        pooled_views = []
        for view in range(2):
            features = self.backbone.forward_features(
                sample[:, view],
                reference=reference[:, view],
                scoring_sample=(
                    None if scoring_sample is None else scoring_sample[:, view]
                ),
            )
            # Pool while the shared backbone still holds this view's masks.
            pooled_views.append(self.backbone.forward_head(features, pre_logits=True))
            self.view_pruning_info.append(self.backbone._tactile_pruning_info.copy())
        return self.head(torch.cat(pooled_views, dim=1))
