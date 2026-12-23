"""timm VisionTransformer factory with reference-conditioned token pruning.

Adapted from timm's VisionTransformer (Apache-2.0).
Copyright 2019 Ross Wightman; Copyright 2020, Ross Wightman.
Modified for reference-conditioned pruning, optional positional embeddings,
and pooling that excludes padded tokens.
See LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import timm
import torch
from timm.data import resolve_model_data_config
from timm.models.vision_transformer import VisionTransformer
from torchvision.transforms import Normalize

from src.algorithm.pruning import RejectedTokenPolicy, TactileTokenPruner
from src.algorithm.scoring import BrightnessSaturationMasking, ScoringFunction
from src.model.anytouch import (
    ANYTOUCH_IMAGENET_MEAN,
    ANYTOUCH_IMAGENET_STD,
    ANYTOUCH_MODEL_NAME,
    create_anytouch_vit,
    load_anytouch_checkpoint,
)

__all__ = [
    "RejectedTokenPolicy",
    "ScoringFunction",
    "TactileTokenPruner",
    "apply_tactile_token_pruning_patch",
    "create_tactile_pruned_vit",
]


def make_tactile_pruned_vit_class(
    transformer_class: type[VisionTransformer],
) -> type[VisionTransformer]:
    """Create a patched VisionTransformer subclass preserving the original class."""

    class TactilePrunedVisionTransformer(transformer_class):  # type: ignore[misc, valid-type]
        """VisionTransformer subclass that requires a reference image."""

        token_pruner: TactileTokenPruner
        _tactile_patch_size: int
        _tactile_input_normalizer: torch.nn.Module
        use_positional_embeddings: bool

        def forward_features(
            self,
            x: torch.Tensor,
            *,
            reference: torch.Tensor,
            scoring_sample: torch.Tensor | None = None,
            attn_mask: torch.Tensor | None = None,
            is_causal: bool = False,
        ) -> torch.Tensor:
            if attn_mask is not None or is_causal:
                raise NotImplementedError(
                    "Tactile token pruning does not support attention masks "
                    "or causal attention"
                )
            if getattr(self, "grad_checkpointing", False):
                raise NotImplementedError(
                    "Tactile token pruning does not support timm gradient checkpointing"
                )
            # Ruan et. al scorer operates on the raw image, not background subtracted.
            # we only need this case because of force_faf dataset
            if scoring_sample is None or isinstance(
                self.token_pruner.scoring_function, BrightnessSaturationMasking
            ):
                scoring_input = x
            else:
                scoring_input = scoring_sample
            x = self._tactile_input_normalizer(x)
            x = self.patch_embed(x)
            if self.use_positional_embeddings:
                x = self._pos_embed(x)
            else:
                prefix_tokens = []
                if self.cls_token is not None:
                    prefix_tokens.append(self.cls_token.expand(x.shape[0], -1, -1))
                if self.reg_token is not None:
                    prefix_tokens.append(self.reg_token.expand(x.shape[0], -1, -1))
                dist_token = getattr(self, "dist_token", None)
                if dist_token is not None:
                    prefix_tokens.append(dist_token.expand(x.shape[0], -1, -1))
                if prefix_tokens:
                    x = torch.cat([*prefix_tokens, x], dim=1)
                x = self.pos_drop(x)
            x, patch_mask, token_mask = self.token_pruner(
                x,
                scoring_input,
                reference,
                self._tactile_patch_size,
                num_prefix_tokens=self.num_prefix_tokens,
            )
            self._tactile_pruning_info["patch_mask"] = patch_mask
            self._tactile_pruning_info["token_mask"] = token_mask

            #essentially follow the base implementation of timm vit
            x = self.patch_drop(x)
            x = self.norm_pre(x)
            if hasattr(self, "_tome_info"):
                if not bool(patch_mask.all().item()):
                    raise ValueError(
                        "ToMe does not support pruned token sequences (TTP + ToMe)"
                    )
                x = self.blocks(x)
                output_token_mask = token_mask.new_ones(x.shape[:2])
            # if all sequences in our batch are same length (unlikely for training, guaranteed for inference w/ batch size 1 obviously)
            elif bool(token_mask.all().item()):
                x = self.blocks(x)
                output_token_mask = token_mask
            # if not all seqs in batch same # of tokens, -> mask them
            else:
                block_attn_mask = token_mask[:, None, None, :]
                for block in self.blocks:
                    x = block(x, attn_mask=block_attn_mask)
                x = x.masked_fill(~token_mask.unsqueeze(-1), 0)
                output_token_mask = token_mask
            self._tactile_pruning_info["output_token_mask"] = output_token_mask
            x = self.norm(x)
            x = x.masked_fill(~output_token_mask.unsqueeze(-1), 0)
            return x

        # exclude padded when pooling.
        def pool(
            self,
            x: torch.Tensor,
            pool_type: str | None = None,
        ) -> torch.Tensor:
            """Apply timm pooling while excluding padded pruned-token slots."""
            token_mask = self._tactile_pruning_info.get("output_token_mask")
            if token_mask is None:
                token_mask = self._tactile_pruning_info.get("token_mask")
            if token_mask is None:
                return super().pool(x, pool_type=pool_type)
            if self.attn_pool is not None:
                raise NotImplementedError(
                    "Tactile token pruning does not support timm attention pooling"
                )

            pool_type = self.global_pool if pool_type is None else pool_type
            if not pool_type:
                return x
            if pool_type == "token":
                return x[:, 0]

            if self.pool_include_prefix:
                pooled_tokens = x
                pooled_mask = token_mask
            else:
                pooled_tokens = x[:, self.num_prefix_tokens :]
                pooled_mask = token_mask[:, self.num_prefix_tokens :]
            pooled_mask = pooled_mask.to(device=x.device, dtype=torch.bool)
            mask = pooled_mask.unsqueeze(-1)
            counts = pooled_mask.sum(dim=1).clamp_min(1).to(dtype=x.dtype)
            mean_pooled = (pooled_tokens * mask).sum(dim=1) / counts.unsqueeze(-1)

            if pool_type == "avg":
                return mean_pooled
            if pool_type == "max":
                return pooled_tokens.masked_fill(~mask, torch.finfo(x.dtype).min).amax(
                    dim=1
                )
            if pool_type == "avgmax":
                max_pooled = pooled_tokens.masked_fill(
                    ~mask,
                    torch.finfo(x.dtype).min,
                ).amax(dim=1)
                return 0.5 * (max_pooled + mean_pooled)
            assert not pool_type, f"Unknown pool type {pool_type}"
            return x

        def forward(
            self,
            x: torch.Tensor,
            *,
            reference: torch.Tensor,
            scoring_sample: torch.Tensor | None = None, # this is None for all except force_faf experiment
            attn_mask: torch.Tensor | None = None,
            is_causal: bool = False,
        ) -> torch.Tensor:
            x = self.forward_features(
                x,
                reference=reference,
                scoring_sample=scoring_sample,
                attn_mask=attn_mask,
                is_causal=is_causal,
            )
            x = self.forward_head(x)
            return x

        def forward_intermediates(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError(
                "Tactile token pruning does not support timm intermediate feature APIs"
            )

        def get_intermediate_layers(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError(
                "Tactile token pruning does not support timm intermediate feature APIs"
            )

        def set_grad_checkpointing(self, enable: bool = True) -> None:
            if enable:
                raise NotImplementedError(
                    "Tactile token pruning does not support timm gradient checkpointing"
                )
            return super().set_grad_checkpointing(enable)

        def no_weight_decay(self) -> set[str]:
            """Exclude all learned prefix tokens from weight decay."""
            names = super().no_weight_decay()
            if self.reg_token is not None:
                names.add("reg_token")
            return names

    return TactilePrunedVisionTransformer


def apply_tactile_token_pruning_patch(
    model: VisionTransformer,
    scoring_function: ScoringFunction,
    *,
    rejected_token_policy: RejectedTokenPolicy = "mean",
    use_positional_embeddings: bool = True,
    input_value_range: Sequence[float] = (0, 255),
    normalization: tuple[Sequence[float], Sequence[float]] | None = None,
) -> VisionTransformer:
    """Patch a timm VisionTransformer in-place with tactile token pruning."""
    if not isinstance(model, VisionTransformer):
        raise TypeError(
            "apply_tactile_token_pruning_patch only supports timm "
            "VisionTransformer models"
        )
    if getattr(model.patch_drop, "prob", 0) > 0:
        raise NotImplementedError(
            "TODO: tactile token pruning does not support timm patch dropout"
        )
    if getattr(model, "grad_checkpointing", False):
        raise NotImplementedError(
            "apply_tactile_token_pruning_patch does not support timm "
            "gradient checkpointing"
        )
    if getattr(model, "dynamic_img_size", False):
        raise NotImplementedError(
            "apply_tactile_token_pruning_patch does not support dynamic image sizes"
        )
    if getattr(model.patch_embed, "dynamic_img_pad", False):
        raise NotImplementedError(
            "apply_tactile_token_pruning_patch does not support dynamic image padding"
        )
    patch_height, patch_width = model.patch_embed.patch_size
    if patch_height != patch_width:
        raise NotImplementedError(
            "apply_tactile_token_pruning_patch only supports square patch sizes"
        )

    token_pruner = TactileTokenPruner(
        scoring_function,
        rejected_token_policy=rejected_token_policy,
    )
    tactile_transformer = make_tactile_pruned_vit_class(model.__class__)
    model.__class__ = tactile_transformer
    model.token_pruner = token_pruner
    model._tactile_patch_size = int(patch_height)
    model.use_positional_embeddings = use_positional_embeddings
    model._tactile_input_normalizer = torch.nn.Identity()
    if normalization is not None:
        input_min, input_max = (float(value) for value in input_value_range)
        input_scale = input_max - input_min
        mean, std = normalization
        model._tactile_input_normalizer = Normalize(
            mean=tuple(input_min + input_scale * float(value) for value in mean),
            std=tuple(input_scale * float(value) for value in std),
        )
    model._tactile_pruning_info = {
        "patch_mask": None,
        "token_mask": None,
        "output_token_mask": None,
    }
    return model


def create_tactile_pruned_vit(
    model_name: str,
    scoring_function: ScoringFunction,
    pretrained: bool = False,
    *,
    pretrained_normalization: bool | None = None,
    rejected_token_policy: RejectedTokenPolicy = "mean",
    use_positional_embeddings: bool = True,
    input_value_range: Sequence[float] = (0, 255),
    **kwargs: Any,
) -> VisionTransformer:
    """Create a timm ViT with independent weight and preprocessing provenance."""
    if model_name == ANYTOUCH_MODEL_NAME:
        if not use_positional_embeddings:
            raise ValueError("AnyTouch requires positional embeddings")
        checkpoint_path = kwargs.pop("checkpoint_path", None)
        model = create_anytouch_vit(**kwargs)
        if pretrained:
            if checkpoint_path is None:
                raise ValueError(
                    "pretrained AnyTouch requires model.kwargs.checkpoint_path"
                )
            load_anytouch_checkpoint(model, checkpoint_path)
        if pretrained_normalization is None:
            pretrained_normalization = pretrained
        normalization = (
            (ANYTOUCH_IMAGENET_MEAN, ANYTOUCH_IMAGENET_STD)
            if pretrained_normalization
            else None
        )
    else:
        model = timm.create_model(model_name, pretrained=pretrained, **kwargs)
        if pretrained_normalization is None:
            pretrained_normalization = pretrained
        data_config = (
            resolve_model_data_config(model) if pretrained_normalization else None
        )
        normalization = None
        if data_config is not None:
            # channel repeats is usually 1 because len(data_config["mean"]) = 3 and
            # if we process single image, then model.patch_embed.proj.in_channels = 3
            # channel repeats is useful when we stack multiple images.
            channel_repeats = int(model.patch_embed.proj.in_channels) // len(
                data_config["mean"]
            )
            normalization = (
                tuple(data_config["mean"]) * channel_repeats,
                tuple(data_config["std"]) * channel_repeats,
            )
    return apply_tactile_token_pruning_patch(
        model,
        scoring_function,
        rejected_token_policy=rejected_token_policy,
        use_positional_embeddings=use_positional_embeddings,
        input_value_range=input_value_range,
        normalization=normalization,
    )
