"""Reference-conditioned pruning for tokenized tactile ViT patches."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from src.algorithm.scoring import ScoringFunction

RejectedTokenPolicy = Literal["mean"]


class TactileTokenPruner(nn.Module):
    """Keep selected patches and summarize rejected patch token embeddings."""

    scoring_function: ScoringFunction
    rejected_token_policy: RejectedTokenPolicy

    def __init__(
        self,
        scoring_function: ScoringFunction,
        *,
        rejected_token_policy: RejectedTokenPolicy = "mean",
    ) -> None:
        super().__init__()
        if rejected_token_policy != "mean":
            raise ValueError(
                f"unsupported rejected token policy: {rejected_token_policy!r}"
            )
        self.scoring_function = scoring_function
        self.rejected_token_policy = rejected_token_policy

    def forward(
        self,
        tokens: torch.Tensor,
        sample: torch.Tensor,
        reference: torch.Tensor,
        patch_size: int,
        *,
        num_prefix_tokens: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return padded retained/summary tokens, patch mask, and token mask."""
        prefix_tokens = tokens[:, :num_prefix_tokens]
        patch_tokens = tokens[:, num_prefix_tokens:]
        batch_size, patch_token_count, channels = patch_tokens.shape

        patch_mask = self.scoring_function(sample, reference, patch_size)
        if patch_mask.shape != (batch_size, patch_token_count):
            raise ValueError(
                "patch mask shape must match patch token shape "
                f"({batch_size}, {patch_token_count})"
            )

        keep_mask = patch_mask.to(device=tokens.device, dtype=torch.bool)
        keep_counts = keep_mask.sum(dim=1)
        rejected_mask = ~keep_mask
        rejected_counts = rejected_mask.sum(dim=1)
        has_rejected = rejected_counts > 0
        effective_counts = keep_counts + has_rejected

        effective_count = int(effective_counts.max().item())
        patch_indices = torch.arange(patch_token_count, device=tokens.device).expand(
            batch_size,
            -1,
        )
        keep_indices = patch_indices.masked_fill(~keep_mask, patch_token_count).sort(
            dim=1,
        ).values[:, :effective_count]
        token_positions = torch.arange(
            effective_count,
            device=tokens.device,
        ).unsqueeze(0)
        valid_kept_tokens = token_positions < keep_counts.unsqueeze(1)
        keep_indices = keep_indices.masked_fill(~valid_kept_tokens, 0)

        pruned_patch_tokens = patch_tokens.gather(
            dim=1,
            index=keep_indices.unsqueeze(-1).expand(
                batch_size,
                effective_count,
                channels,
            ),
        )
        pruned_patch_tokens = pruned_patch_tokens.masked_fill(
            ~valid_kept_tokens.unsqueeze(-1),
            0,
        )
        rejected_mean = (patch_tokens * rejected_mask.unsqueeze(-1)).sum(dim=1)
        rejected_mean = rejected_mean / rejected_counts.clamp_min(1).unsqueeze(-1)
        summary_positions = (token_positions == keep_counts.unsqueeze(1)) & (
            has_rejected.unsqueeze(1)
        )
        pruned_patch_tokens = torch.where(
            summary_positions.unsqueeze(-1),
            rejected_mean.unsqueeze(1),
            pruned_patch_tokens,
        )
        valid_patch_tokens = token_positions < effective_counts.unsqueeze(1)

        if num_prefix_tokens > 0:
            valid_prefix_tokens = torch.ones(
                batch_size,
                num_prefix_tokens,
                device=tokens.device,
                dtype=torch.bool,
            )
            return (
                torch.cat([prefix_tokens, pruned_patch_tokens], dim=1),
                patch_mask,
                torch.cat([valid_prefix_tokens, valid_patch_tokens], dim=1),
            )
        return pruned_patch_tokens, patch_mask, valid_patch_tokens


__all__ = ["RejectedTokenPolicy", "ScoringFunction", "TactileTokenPruner"]
