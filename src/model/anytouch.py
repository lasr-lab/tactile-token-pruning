"""Load the static AnyTouch checkpoint into a standard timm ViT."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import timm
import torch
from timm.models.vision_transformer import VisionTransformer
from torch import nn

ANYTOUCH_MODEL_NAME = "anytouch_vit_large_patch14_224"
ANYTOUCH_IMAGENET_MEAN = (0.485, 0.456, 0.406)
ANYTOUCH_IMAGENET_STD = (0.229, 0.224, 0.225)

_TIMM_BACKBONE = "vit_large_patch14_clip_224.datacompxl"
_SENSOR_GROUPS = 10
_SENSOR_TOKENS = 5


def _mask_sensor_position_gradients(gradient: torch.Tensor) -> torch.Tensor:
    """Keep timm's register-token position slots fixed at zero."""
    gradient = gradient.clone()
    gradient[:, 1 : 1 + _SENSOR_TOKENS].zero_()
    return gradient


def create_anytouch_vit(
    *,
    num_classes: int = 0,
    projection_dim: int = 768,
    sensor_index: int = 0,
    **kwargs: Any,
) -> VisionTransformer:
    """Create AnyTouch's architecture using an ordinary timm ViT."""
    if sensor_index != -1 and not 0 <= sensor_index < _SENSOR_GROUPS:
        raise ValueError(
            "sensor_index must be -1 (universal) or in "
            f"[0, {_SENSOR_GROUPS}), got {sensor_index}"
        )

    model = timm.create_model(
        _TIMM_BACKBONE,
        pretrained=False,
        num_classes=0,
        reg_tokens=_SENSOR_TOKENS,
        **kwargs,
    )
    if not isinstance(model, VisionTransformer):
        raise TypeError(f"{_TIMM_BACKBONE!r} is not a timm VisionTransformer")

    assert model.pos_embed is not None
    with torch.no_grad():
        model.pos_embed[:, 1 : 1 + _SENSOR_TOKENS].zero_()
    model.pos_embed.register_hook(_mask_sensor_position_gradients)

    factory_kwargs = {
        "device": model.cls_token.device,
        "dtype": model.cls_token.dtype,
    }
    # timm applies fc_norm before its task head. Using that slot for AnyTouch's
    # 1024 -> 768 projection keeps the standard ViT forward path unchanged.
    model.fc_norm = nn.Linear(
        model.embed_dim,
        projection_dim,
        bias=False,
        **factory_kwargs,
    )
    model.head = (
        nn.Linear(projection_dim, num_classes, **factory_kwargs)
        if num_classes > 0
        else nn.Identity()
    )
    model.num_classes = num_classes
    model.num_features = model.head_hidden_size = projection_dim
    model.anytouch_sensor_index = sensor_index
    return model


def collapse_anytouch_static_patch_embedding(weight: torch.Tensor) -> torch.Tensor:
    """Collapse AnyTouch's repeated-image Conv3d stem to an exact Conv2d stem."""
    # Derived from AnyTouch's static probe input and video patch embedding:
    # https://github.com/GeWu-Lab/AnyTouch/blob/main/model/linear_probe.py
    # https://github.com/GeWu-Lab/AnyTouch/blob/main/model/mae_model.py
    # AnyTouch is MIT licensed.
    return weight.sum(dim=1)


def load_anytouch_checkpoint(
    model: VisionTransformer,
    checkpoint_path: str | Path,
) -> None:
    """Convert and load the official aligned AnyTouch encoder checkpoint."""
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location="cpu",
            weights_only=True,
        )
    if not isinstance(checkpoint, Mapping) or not isinstance(
        checkpoint.get("model"), Mapping
    ):
        raise ValueError("AnyTouch checkpoint must contain a 'model' state mapping")

    source_state = checkpoint["model"]
    prefix = "touch_mae_model."

    # Key names come from AnyTouch's MIT-licensed aligned-checkpoint loader:
    # https://github.com/GeWu-Lab/AnyTouch/blob/main/main_probe.py
    def source_tensor(name: str) -> torch.Tensor:
        key = prefix + name
        if key not in source_state:
            raise KeyError(f"AnyTouch checkpoint is missing required key {key!r}")
        value = source_state[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"AnyTouch checkpoint value {key!r} must be a tensor")
        return value

    patch_weight = source_tensor("video_patch_embedding.weight")
    target_patch_shape = tuple(model.patch_embed.proj.weight.shape)
    expected_patch_shape = (
        target_patch_shape[0],
        3,
        3,
        *target_patch_shape[2:],
    )
    if tuple(patch_weight.shape) != expected_patch_shape:
        raise ValueError(
            f"AnyTouch weight {prefix + 'video_patch_embedding.weight'!r} has "
            f"shape {tuple(patch_weight.shape)}, expected {expected_patch_shape}"
        )

    sensor_tokens = source_tensor("sensor_token")
    expected_sensor_shape = (_SENSOR_GROUPS, _SENSOR_TOKENS, model.embed_dim)
    if tuple(sensor_tokens.shape) != expected_sensor_shape:
        raise ValueError(
            f"AnyTouch weight {prefix + 'sensor_token'!r} has shape "
            f"{tuple(sensor_tokens.shape)}, expected {expected_sensor_shape}"
        )

    position = source_tensor("touch_model.embeddings.position_embedding.weight")
    expected_position_shape = (model.patch_embed.num_patches + 1, model.embed_dim)
    if tuple(position.shape) != expected_position_shape:
        raise ValueError(
            "AnyTouch weight "
            f"{prefix + 'touch_model.embeddings.position_embedding.weight'!r} "
            f"has shape {tuple(position.shape)}, expected {expected_position_shape}"
        )

    sensor_index = model.anytouch_sensor_index
    converted = {
        "patch_embed.proj.weight": collapse_anytouch_static_patch_embedding(
            patch_weight
        ),
        "cls_token": source_tensor(
            "touch_model.embeddings.class_embedding"
        ).view(1, 1, -1),
        "reg_token": sensor_tokens[sensor_index].unsqueeze(0),
        # AnyTouch has no positional entries for sensor tokens.
        "pos_embed": torch.cat(
            (
                position[:1],
                position.new_zeros(_SENSOR_TOKENS, model.embed_dim),
                position[1:],
            ),
            dim=0,
        ).unsqueeze(0),
        "norm_pre.weight": source_tensor("touch_model.pre_layrnorm.weight"),
        "norm_pre.bias": source_tensor("touch_model.pre_layrnorm.bias"),
        "norm.weight": source_tensor("touch_model.post_layernorm.weight"),
        "norm.bias": source_tensor("touch_model.post_layernorm.bias"),
        "fc_norm.weight": source_tensor("touch_projection.weight"),
    }

    direct_layer_map = (
        ("norm1.weight", "layer_norm1.weight"),
        ("norm1.bias", "layer_norm1.bias"),
        ("attn.proj.weight", "self_attn.out_proj.weight"),
        ("attn.proj.bias", "self_attn.out_proj.bias"),
        ("norm2.weight", "layer_norm2.weight"),
        ("norm2.bias", "layer_norm2.bias"),
        ("mlp.fc1.weight", "mlp.fc1.weight"),
        ("mlp.fc1.bias", "mlp.fc1.bias"),
        ("mlp.fc2.weight", "mlp.fc2.weight"),
        ("mlp.fc2.bias", "mlp.fc2.bias"),
    )
    for index in range(len(model.blocks)):
        source_layer = f"touch_model.encoder.layers.{index}."
        target_layer = f"blocks.{index}."
        for target_name, source_name in direct_layer_map:
            converted[target_layer + target_name] = source_tensor(
                source_layer + source_name
            )
        for parameter in ("weight", "bias"):
            converted[target_layer + f"attn.qkv.{parameter}"] = torch.cat(
                [
                    source_tensor(
                        source_layer + f"self_attn.{name}_proj.{parameter}"
                    )
                    for name in ("q", "k", "v")
                ],
                dim=0,
            )

    head_keys = {name for name in model.state_dict() if name.startswith("head.")}
    incompatible = model.load_state_dict(converted, strict=False)
    if (
        set(incompatible.missing_keys) != head_keys
        or incompatible.unexpected_keys
    ):
        raise RuntimeError(
            "AnyTouch encoder load was not strict apart from the downstream head: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )


__all__ = [
    "ANYTOUCH_IMAGENET_MEAN",
    "ANYTOUCH_IMAGENET_STD",
    "ANYTOUCH_MODEL_NAME",
    "collapse_anytouch_static_patch_embedding",
    "create_anytouch_vit",
    "load_anytouch_checkpoint",
]
