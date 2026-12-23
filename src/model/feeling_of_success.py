"""Dual-GelSight classifier around one shared tactile ViT."""

from __future__ import annotations

import torch
from torch import nn


class FeelingOfSuccessClassifier(nn.Module):
    """Encode A/B independently and classify their concatenated CLS features."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        feature_dim = int(backbone.num_features)
        self.head = nn.Linear(2 * feature_dim, 2)
        self.num_prefix_tokens = int(backbone.num_prefix_tokens)
        self._tactile_patch_size = int(backbone._tactile_patch_size)
        self.use_positional_embeddings = bool(backbone.use_positional_embeddings)
        self._tactile_pruning_info: dict[str, torch.Tensor] = {}

    def no_weight_decay(self) -> set[str]:
        """Return prefixed backbone parameters excluded from weight decay."""
        return {
            f"backbone.{parameter_name}"
            for parameter_name in self.backbone.no_weight_decay()
        }

    def forward(
        self,
        sample: torch.Tensor,
        *,
        reference: torch.Tensor,
        scoring_sample: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = sample.shape[0]
        features = self.backbone.forward_features(
            sample.flatten(0, 1),
            reference=reference.flatten(0, 1),
            scoring_sample=(
                None if scoring_sample is None else scoring_sample.flatten(0, 1)
            ),
        )
        self._tactile_pruning_info = {
            name: mask.reshape(batch_size, 2, *mask.shape[1:])
            for name, mask in self.backbone._tactile_pruning_info.items()
        }
        cls_features = self.backbone.forward_head(
            features,
            pre_logits=True,
        ).reshape(batch_size, 2, -1)
        fused_cls = torch.cat((cls_features[:, 0], cls_features[:, 1]), dim=1)
        return self.head(fused_cls)


__all__ = ["FeelingOfSuccessClassifier"]
