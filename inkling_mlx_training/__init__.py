# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""Differentiable Metal kernels and staged checkpointing for Inkling-2-Mini training on MLX."""

from .attention import bounded as flash_attention_bounded
from .attention import check_operator as check_attention_operator
from .attention import flash_relative_attention
from .checkpointing import (
    DEFAULT_LOSS_CHUNK_SIZE,
    accumulate_projection_inputs,
    checkpoint_training_layers,
    ordered_expert_inputs,
    projected_loss_and_grad,
    restore_checkpoint_layers,
    restore_projection_inputs,
    softcapped_cross_entropy_loss,
    staged_grad,
)
from .kernels import (
    attn_gate_mul,
    cast_lora_bfloat16,
    clear_message_gate_cache,
    depth_attention,
    dynamic_short_convolution_k4,
    fast_training_router,
    fused_softcap_cross_entropy,
    gather_ordered_inputs,
    install_training_kernels,
    l2_clip_fused,
    make_chunked_moe_call,
    mg_tanh_blend,
    restore_training_kernels,
    scatter_weighted_sum,
    short_convolution_k4,
    softcapped_swiglu_interleaved,
)
from .patches import disable_training_patches, enable_training_patches, training_patches

__all__ = [
    "DEFAULT_LOSS_CHUNK_SIZE",
    "accumulate_projection_inputs",
    "attn_gate_mul",
    "cast_lora_bfloat16",
    "check_attention_operator",
    "checkpoint_training_layers",
    "clear_message_gate_cache",
    "depth_attention",
    "disable_training_patches",
    "dynamic_short_convolution_k4",
    "enable_training_patches",
    "fast_training_router",
    "flash_attention_bounded",
    "flash_relative_attention",
    "fused_softcap_cross_entropy",
    "gather_ordered_inputs",
    "install_training_kernels",
    "l2_clip_fused",
    "make_chunked_moe_call",
    "mg_tanh_blend",
    "ordered_expert_inputs",
    "projected_loss_and_grad",
    "restore_checkpoint_layers",
    "restore_projection_inputs",
    "restore_training_kernels",
    "scatter_weighted_sum",
    "short_convolution_k4",
    "softcapped_cross_entropy_loss",
    "softcapped_swiglu_interleaved",
    "staged_grad",
    "training_patches",
]
