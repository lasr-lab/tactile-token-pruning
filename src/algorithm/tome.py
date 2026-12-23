"""ToMe baseline integration for timm VisionTransformer models.

This module is derived from facebookresearch/ToMe:
https://github.com/facebookresearch/ToMe

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
This module, including project modifications, is licensed under CC BY-NC 4.0:
https://creativecommons.org/licenses/by-nc/4.0/legalcode.en
"""

from __future__ import annotations

import math
from typing import Any, List, Protocol, Tuple, Union

import torch
from timm.models.vision_transformer import Attention, Block, VisionTransformer

# I needed to change this because Python 3.8 on the jetson didnt like the other type hint
RValue = Union[int, List[int], Tuple[int, float]]


class MergeFn(Protocol):
    """Callable interface for ToMe merge and unmerge closures."""

    def __call__(self, x: torch.Tensor, mode: str = "mean") -> torch.Tensor: ...

__all__ = [
    "ToMeAttention",
    "ToMeBlock",
    "apply_tome_patch",
    "bipartite_soft_matching",
    "merge_source",
    "merge_wavg",
    "parse_r",
]


def parse_r(num_layers: int, r: RValue) -> list[int]:
    """Convert a constant or scheduled token reduction into per-layer values."""
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")

    inflect = 0.0
    if isinstance(r, list):
        if len(r) < num_layers:
            r = r + [0] * (num_layers - len(r))
        return list(r)
    if isinstance(r, tuple):
        r, inflect = r

    if num_layers == 1:
        return [int(r)]

    min_val = int(r * (1.0 - inflect))
    max_val = 2 * r - min_val
    step = (max_val - min_val) / (num_layers - 1)

    return [int(min_val + step * i) for i in range(num_layers)]


def do_nothing(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """Return a tensor unchanged when no token merge is requested."""
    del mode
    return x


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    class_token: bool = False,
    distill_token: bool = False,
) -> tuple[MergeFn, MergeFn]:
    """Create ToMe merge/unmerge functions using balanced bipartite matching."""
    protected = 0
    if class_token:
        protected += 1
    if distill_token:
        protected += 1

    token_count = metric.shape[1]
    r = min(r, (token_count - protected) // 2)

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)

        if class_token:
            scores[..., 0, :] = -math.inf
        if distill_token:
            scores[..., :, 0] = -math.inf

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

        if class_token:
            unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        batch_size, src_tokens, channels = src.shape
        unm = src.gather(
            dim=-2,
            index=unm_idx.expand(batch_size, src_tokens - r, channels),
        )
        src = src.gather(dim=-2, index=src_idx.expand(batch_size, r, channels))
        dst = dst.scatter_reduce(
            dim=-2,
            index=dst_idx.expand(batch_size, r, channels),
            src=src,
            reduce=mode,
        )

        if distill_token:
            return torch.cat(
                [unm[:, :1], dst[:, :1], unm[:, 1:], dst[:, 1:]],
                dim=1,
            )
        return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        batch_size, _, channels = unm.shape

        src = dst.gather(dim=-2, index=dst_idx.expand(batch_size, r, channels))

        out = torch.zeros(
            batch_size,
            metric.shape[1],
            channels,
            device=x.device,
            dtype=x.dtype,
        )

        out[..., 1::2, :] = dst
        out.scatter_(
            dim=-2,
            index=(2 * unm_idx).expand(batch_size, unm_len, channels),
            src=unm,
        )
        out.scatter_(
            dim=-2,
            index=(2 * src_idx).expand(batch_size, r, channels),
            src=src,
        )

        return out

    return merge, unmerge


def merge_wavg(
    merge: MergeFn,
    x: torch.Tensor,
    size: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge tokens using a weighted average and return updated token sizes."""
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")

    x = x / size
    return x, size


def merge_source(
    merge: MergeFn,
    x: torch.Tensor,
    source: torch.Tensor | None = None,
) -> torch.Tensor:
    """Track which original tokens contributed to each merged token."""
    if source is None:
        batch_size, token_count, _ = x.shape
        source = torch.eye(token_count, device=x.device)[None, ...].expand(
            batch_size,
            token_count,
            token_count,
        )

    source = merge(source, mode="amax")
    return source


class ToMeBlock(Block):
    """timm transformer block patched to merge tokens between attention and MLP."""

    _tome_info: dict[str, Any]

    def _drop_path1(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.drop_path1(x)
            if hasattr(self, "drop_path1")
            else self.drop_path(x)
        )

    def _drop_path2(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.drop_path2(x)
            if hasattr(self, "drop_path2")
            else self.drop_path(x)
        )

    def _layer_scale1(self, x: torch.Tensor) -> torch.Tensor:
        return self.ls1(x) if hasattr(self, "ls1") else x

    def _layer_scale2(self, x: torch.Tensor) -> torch.Tensor:
        return self.ls2(x) if hasattr(self, "ls2") else x

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        tome_info = self._tome_info
        attn_size = tome_info["size"] if tome_info["prop_attn"] else None
        x_attn, metric = self.attn(
            self.norm1(x),
            attn_size,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )
        x = x + self._drop_path1(self._layer_scale1(x_attn))

        r = tome_info["r"].pop(0)
        if r > 0:
            merge, _ = bipartite_soft_matching(
                metric,
                r,
                tome_info["class_token"],
                tome_info["distill_token"],
            )
            if tome_info["trace_source"]:
                tome_info["source"] = merge_source(merge, x, tome_info["source"])
            x, tome_info["size"] = merge_wavg(merge, x, tome_info["size"])

        x = x + self._drop_path2(self._layer_scale2(self.mlp(self.norm2(x))))
        return x


class ToMeAttention(Attention):
    """timm attention patched to return ToMe matching metrics."""

    def forward(
        self,
        x: torch.Tensor,
        size: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attn_mask is not None or is_causal:
            raise NotImplementedError(
                "ToMeAttention does not support attention masks or causal attention"
            )

        batch_size, token_count, channels = x.shape
        head_dim = getattr(self, "head_dim", channels // self.num_heads)
        attn_dim = getattr(self, "attn_dim", self.num_heads * head_dim)
        gate = (
            self.gate(x).sigmoid()
            if getattr(self, "gate", None) is not None
            else None
        )
        qkv = (
            self.qkv(x)
            .reshape(
                batch_size,
                token_count,
                3,
                self.num_heads,
                head_dim,
            )
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        if hasattr(self, "q_norm"):
            q = self.q_norm(q)
            k = self.k_norm(k)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(batch_size, token_count, attn_dim)
        if hasattr(self, "norm"):
            x = self.norm(x)
        if gate is not None:
            x = x * gate
        x = self.proj(x)
        x = self.proj_drop(x)

        return x, k.mean(1)


def make_tome_class(transformer_class: type[VisionTransformer]) -> type[VisionTransformer]:
    """Create a patched VisionTransformer subclass preserving the original class."""

    class ToMeVisionTransformer(transformer_class):  # type: ignore[misc, valid-type]
        """VisionTransformer subclass that resets ToMe state on each forward pass."""

        def _reset_tome_info(self) -> None:
            if getattr(self, "grad_checkpointing", False):
                raise NotImplementedError(
                    "ToMe patch does not support timm gradient checkpointing"
                )
            self._tome_info["r"] = parse_r(len(self.blocks), self.r)
            self._tome_info["size"] = None
            self._tome_info["source"] = None

        def forward_features(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            self._reset_tome_info()
            return super().forward_features(*args, **kwargs)

        def forward_intermediates(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError(
                "ToMe patch does not support timm intermediate feature APIs"
            )

        def get_intermediate_layers(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError(
                "ToMe patch does not support timm intermediate feature APIs"
            )

        def set_grad_checkpointing(self, enable: bool = True) -> None:
            if enable:
                raise NotImplementedError(
                    "ToMe patch does not support timm gradient checkpointing"
                )
            return super().set_grad_checkpointing(enable)

    return ToMeVisionTransformer


def apply_tome_patch(
    model: VisionTransformer,
    *,
    trace_source: bool = False,
    prop_attn: bool = True,
) -> VisionTransformer:
    """Patch a timm VisionTransformer in-place with ToMe and return it."""
    if not isinstance(model, VisionTransformer):
        raise TypeError("apply_tome_patch only supports timm VisionTransformer models")
    if getattr(model, "num_reg_tokens", 0) > 0:
        raise TypeError(
            "apply_tome_patch does not support timm VisionTransformer register tokens"
        )
    if getattr(model, "grad_checkpointing", False):
        raise NotImplementedError(
            "apply_tome_patch does not support timm gradient checkpointing"
        )
    if hasattr(model, "token_pruner"):
        from src.algorithm.scoring import KeepAll, PairwiseOr

        scorer = model.token_pruner.scoring_function
        inner_scorer = scorer.base if isinstance(scorer, PairwiseOr) else scorer
        if not isinstance(inner_scorer, KeepAll):
            raise ValueError(
                "apply_tome_patch only supports dense (KeepAll) models; "
                "TTP + ToMe is not supported"
            )

    for block in model.blocks:
        if not isinstance(block, Block):
            raise TypeError(
                "apply_tome_patch only supports timm VisionTransformer models "
                "with timm Block modules"
            )
        if not isinstance(block.attn, Attention):
            raise TypeError(
                "apply_tome_patch only supports timm VisionTransformer models "
                "with timm Attention modules"
            )
        if not hasattr(block.attn, "qkv") or not hasattr(block.attn, "proj"):
            raise TypeError(
                "apply_tome_patch only supports timm Attention modules with fused qkv"
            )

    tome_transformer = make_tome_class(model.__class__)
    model.__class__ = tome_transformer
    model.r = 0
    model._tome_info = {
        "r": model.r,
        "size": None,
        "source": None,
        "trace_source": trace_source,
        "prop_attn": prop_attn,
        "class_token": model.cls_token is not None,
        "distill_token": False,
    }

    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    for module in model.modules():
        if isinstance(module, Block):
            module.__class__ = ToMeBlock
            module._tome_info = model._tome_info
        elif isinstance(module, Attention):
            module.__class__ = ToMeAttention

    return model
