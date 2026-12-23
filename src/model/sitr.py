"""SITR downstream heads around shared tactile backbones."""

from __future__ import annotations

import torch
from torch import nn


def flatten_sitr_pose_pair(
    sample: torch.Tensor,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten ordered initial/final RGB frames and repeat their reference."""
    initial, final = sample.split(3, dim=1)
    flat_sample = torch.stack((initial, final), dim=1).flatten(0, 1)
    flat_reference = (
        reference[:, None].expand(-1, 2, -1, -1, -1).flatten(0, 1)
    )
    return flat_sample, flat_reference


class SitrPoseRegressor(nn.Module):
    """Encode an ordered RGB frame pair and regress from fused CLS features."""

    def __init__(self, backbone: nn.Module, *, output_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2 * int(backbone.num_features), output_dim)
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
        flat_sample, flat_reference = flatten_sitr_pose_pair(sample, reference)
        flat_scoring_sample = None
        if scoring_sample is not None:
            flat_scoring_sample, _ = flatten_sitr_pose_pair(
                scoring_sample,
                reference,
            )
        features = self.backbone.forward_features(
            flat_sample,
            reference=flat_reference,
            scoring_sample=flat_scoring_sample,
        )
        self._tactile_pruning_info = {
            name: mask.reshape(batch_size, 2, *mask.shape[1:])
            for name, mask in self.backbone._tactile_pruning_info.items()
        }
        frame_features = self.backbone.forward_head(
            features,
            pre_logits=True,
        ).reshape(batch_size, 2, -1)
        fused_features = torch.cat(
            (frame_features[:, 0], frame_features[:, 1]),
            dim=1,
        )
        return self.head(fused_features)


__all__ = ["SitrPoseRegressor", "flatten_sitr_pose_pair"]
