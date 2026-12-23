"""FLOPs calculation for timm vision transformer blocks."""

import torch
from timm.models.vision_transformer import VisionTransformer
from torch.utils.flop_counter import FlopCounterMode

__all__ = ["calculate_transformer_flops"]


def calculate_transformer_flops(
    model: VisionTransformer,
    sequence_length: int,
) -> int:
    """Count batch-one forward FLOPs through ``model.blocks`` only.

    ``sequence_length`` is the total encoder input length, including prefix and
    summary tokens. Embedding, final normalization, pooling, classification, and
    tactile pruning or scoring are excluded.

    The result follows ``FlopCounterMode``'s registered matrix-operation
    convention, where one multiply-add is two FLOPs. Layer normalization,
    softmax, activations, bias and residual additions, and other elementwise
    operations are not counted.
    """
    block_parameter = next(model.blocks.parameters())
    tokens = block_parameter.new_zeros((1, sequence_length, model.embed_dim))
    block_modules = list(model.blocks.modules())
    attention_modules = [
        module for module in block_modules if hasattr(module, "fused_attn")
    ]
    fused_attention_states = [
        (module, module.fused_attn) for module in attention_modules
    ]
    training_states = [(module, module.training) for module in block_modules]

    try:
        for module in block_modules:
            module.training = False
        for module in attention_modules:
            module.fused_attn = False
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model.blocks(tokens)
        return counter.get_total_flops()
    finally:
        for module, fused_attn in fused_attention_states:
            module.fused_attn = fused_attn
        for module, training in training_states:
            module.training = training
