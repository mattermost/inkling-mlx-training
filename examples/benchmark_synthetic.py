# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""Minimal synthetic-text benchmark for Inkling-2-Mini LoRA training on Apple Silicon."""

import argparse
import time

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from inkling_mlx_training import DEFAULT_LOSS_CHUNK_SIZE, staged_grad, training_patches

EXPANDED_LORA_CONFIG = {
    "rank": 4,
    "scale": 4.0,
    "dropout": 0.05,
    "keys": [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.gate_proj",
        "self_attn.r_proj",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ],
}

SYNTHETIC_PARAGRAPH = (
    "In a distributed engineering team, reliable communication depends on clear ownership, "
    "reproducible benchmarks, and verifiable documentation. When diagnosing latency across "
    "long context windows, measure memory bandwidth, threadgroup occupancy, and numerical "
    "stability before changing model architecture. "
)


def make_synthetic_tokens(tokenizer, seq_len):
    ids = tokenizer.encode(SYNTHETIC_PARAGRAPH)
    repeated = (ids * (seq_len // len(ids) + 1))[:seq_len]
    return mx.array([repeated], dtype=mx.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="thinkingmachines/Inkling-2-Mini",
        help="Hugging Face model ID or local snapshot path",
    )
    parser.add_argument("--seq-len", type=int, default=4096, help="Total sequence length (>= 2)")
    parser.add_argument(
        "--supervised-tokens",
        type=int,
        default=512,
        help="Number of trailing tokens included in the supervised loss",
    )
    parser.add_argument("--moe-chunk-size", type=int, default=0, help="MoE chunk size (0=off)")
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=DEFAULT_LOSS_CHUNK_SIZE,
        help="Output-head tile size for fused softcap cross-entropy (0=full span)",
    )
    parser.add_argument(
        "--cache-limit-gib",
        type=int,
        default=32,
        help="MLX Metal buffer cache limit in GiB (0 leaves MLX default unchanged)",
    )
    parser.add_argument("--run-optimizer", action="store_true", help="Include one AdamW step")
    args = parser.parse_args()

    if args.seq_len < 2:
        parser.error("--seq-len must be >= 2")
    if not (0 < args.supervised_tokens < args.seq_len):
        parser.error(f"--supervised-tokens must be in [1, {args.seq_len - 1}]")
    if args.moe_chunk_size < 0:
        parser.error("--moe-chunk-size must be >= 0")
    if args.loss_chunk_size < 0:
        parser.error("--loss-chunk-size must be >= 0")
    if args.cache_limit_gib < 0:
        parser.error("--cache-limit-gib must be >= 0")

    mx.disable_compile()
    if args.cache_limit_gib > 0:
        mx.set_cache_limit(args.cache_limit_gib * 2**30)
    mx.reset_peak_memory()

    model, tokenizer = load(args.model)
    model.freeze()
    linear_to_lora_layers(model, 24, EXPANDED_LORA_CONFIG)
    model.train()

    optimizer = optim.AdamW(
        learning_rate=2e-4,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )

    tokens = make_synthetic_tokens(tokenizer, args.seq_len)
    start = args.seq_len - args.supervised_tokens

    with training_patches(model, moe_chunk_size=args.moe_chunk_size):
        mx.reset_peak_memory()
        t0 = time.monotonic()
        (loss, count), grads = staged_grad(
            model, tokens, start=start, loss_chunk_size=args.loss_chunk_size
        )
        mx.eval(loss, count, grads)
        if args.run_optimizer:
            clipped, grad_norm = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(model, clipped)
            mx.eval(model.trainable_parameters(), optimizer.state, grad_norm)
        elapsed = time.monotonic() - t0
        peak_gib = mx.get_peak_memory() / 2**30
        active_gib = mx.get_active_memory() / 2**30
        trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))

    tok_s = args.seq_len / elapsed if elapsed > 0 else 0.0
    print(
        f"seq_len={args.seq_len} sup={count.item()} moe_chunk={args.moe_chunk_size} "
        f"loss_chunk={args.loss_chunk_size} trainable_params={trainable:,} "
        f"loss={loss.item():.4f} wall={elapsed:.2f}s ({tok_s:.1f} tok/s) "
        f"peak={peak_gib:.2f} GiB active={active_gib:.2f} GiB"
    )


if __name__ == "__main__":
    main()
