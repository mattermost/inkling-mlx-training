# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""High-level setup and teardown helpers for Inkling-2-Mini MLX training."""

from contextlib import contextmanager

from mlx_lm.models.inkling2 import layers

from . import attention, checkpointing, kernels

_ORIG_USE_KERNELS = layers._use_kernels
_ORIG_GATHER_SORT = layers._gather_sort
_ORIG_ATTENTION_REF = layers._attention_reference


def enable_training_patches(model, *, moe_chunk_size=0):
    """Install all differentiable Metal kernels, dropout replay, and FP32 accumulation patches.

    Args:
        model: Loaded Inkling-2-Mini model (after applying LoRA wrappers).
        moe_chunk_size: Sequence chunk size for ``SparseMoeBlock`` (``0`` disables chunking
            for best speed while staying near ~31.6 GiB at 11.6K tokens; set to ``2048``
            to further bound transient MoE memory on tighter RAM budgets).
    """
    lm = model.model.language_model
    try:
        layers._use_kernels = lambda: False
        layers._gather_sort = checkpointing.ordered_expert_inputs
        layers._attention_reference = attention.bounded
        checkpointing.checkpoint_training_layers(lm, materialize=False)
        checkpointing.accumulate_projection_inputs()
        kernels.install_training_kernels(moe_chunk_size=moe_chunk_size)
    except Exception:
        disable_training_patches()
        raise


def disable_training_patches():
    """Restore all original mlx_lm Inkling methods for native fused inference."""
    kernels.restore_training_kernels()
    checkpointing.restore_projection_inputs()
    checkpointing.restore_checkpoint_layers()
    layers._use_kernels = _ORIG_USE_KERNELS
    layers._gather_sort = _ORIG_GATHER_SORT
    layers._attention_reference = _ORIG_ATTENTION_REF


@contextmanager
def training_patches(model, *, moe_chunk_size=0):
    """Context manager enabling all differentiable Inkling-2-Mini training patches."""
    enable_training_patches(model, moe_chunk_size=moe_chunk_size)
    try:
        yield
    finally:
        disable_training_patches()
