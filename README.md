# inkling-mlx-training

Differentiable Metal kernels, memory-bounded MoE execution, tiled 200K-vocab softcap cross-entropy, and in-memory staged activation checkpointing for LoRA fine-tuning [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).

Built by Mattermost engineering to make long-context (4K–12K token) local LoRA training fast enough for daily iteration and compact enough to run on a **64 GB Mac** with zero swap and zero disk spill.

## Headline benchmarks (Apple M4 Max, synthetic prose fixtures)

Stock unfused MLX reference training on `Inkling-2-Mini` reached `49.44 GiB` at `4,096` tokens, `104.43 GiB` at `8,192` tokens, and aborted at `119.08 GiB` on ~12K-token sequences before completing a single update. The table below compares a disk-staged baseline (`1.35%` `q+o` LoRA), an initial Metal kernel configuration (`cache_limit=2 GiB`, `moe_chunk_size=2048`, unfused loss head, `99.88%` LoRA), and the current default configuration (`cache_limit=32 GiB`, `moe_chunk_size=0`, `loss_chunk_size=256`, fast BF16 attention backward, and fused non-GEMM kernels, `99.88%` LoRA):

| Workload (`seq_len`, supervised span) | Disk-staged baseline (`1.35%` LoRA) | Initial Metal kernels (`99.88%` LoRA) | Current default (`99.88%` LoRA) | Peak MLX RAM | SSD scratch |
|---|---:|---:|---:|---:|---:|
| Short span (`4,096`, `sup = 512`) | 48.35 s (44.26 GiB) | 21.15 s (25.05 GiB) | **15.55 s** (263.5 tok/s) | **23.70 GiB** | **0 GiB** |
| All-token CPT (`4,096`, `sup = 4,095`) | -- | +22.98 GiB head spike | **16.48 s** (248.6 tok/s) | **23.70 GiB** | **0 GiB** |
| Thinking SFT (`5,500`, `sup = 1,536`) | -- | 31.64 s (27.04 GiB) | **21.96 s** (250.5 tok/s) | **25.10 GiB** | **0 GiB** |
| Max length (`11,614`, `sup = 512`) | 205.11 s (72.34 GiB) | 72.27 s (35.29 GiB) | **48.94 s** (237.3 tok/s) | **31.62 GiB** | **0 GiB** |

At `11,614` tokens, that is a **4.19×** speedup over the disk-staged baseline (`1.48×` over the initial Metal kernels) while training `99.88%` of LoRA-capable weights with `+0.0 MiB` swap. See [BENCHMARKS.md](BENCHMARKS.md) for the complete technical appendix, kernel TFLOP/s tables, tiled loss-head measurements, and numerical verification tolerances.

## What is included

- **`inkling_mlx_training.attention`**: Differentiable Metal FlashAttention-2 forward (`_fwd_kernel`, FP16 MMA for BF16 inputs) and fast BF16 backward (`_bwd_dq_tgmem_kernel` staging `Q`/`dO` in threadgroup memory + `_bwd_dkdv_splitsg_kernel` pairing simdgroups across `dK`/`dV`, plus analytic `dsinks` and generic FP32 fallbacks) supporting Inkling's learned relative position bias, per-token attention sinks, and sliding windows.
- **`inkling_mlx_training.kernels`**: Differentiable Metal forward/backward kernels for:
  - `softcapped_swiglu_interleaved`, `depth_attention` (native forward + Metal backward), and `fast_training_router` (native `expert_routing` forward + analytic VJP)
  - `gather_ordered_inputs` and `scatter_weighted_sum` (atomic-free scatter-add VJP replacing unfused MoE sort/unsort and FP32 routing multiply), plus optional sequence chunking (`make_chunked_moe_call`)
  - `short_convolution_k4`, `dynamic_short_convolution_k4` (preserving cached-prefill windows), `l2_clip_fused`, `mg_tanh_blend` (with cached packed weights and trainable/LoRA guards), `attn_gate_mul`, and `fused_softcap_cross_entropy`
  - `cast_lora_bfloat16` (opt-in BF16 LoRA casting helper) and idempotent `install_training_kernels` / `restore_training_kernels` with CPU fallbacks
- **`inkling_mlx_training.checkpointing`**:
  - `staged_grad`: In-memory activation checkpointing across all 48 logical layer visits (24 physical layers with middle layers 6–17 looped 3×), deduplicating unchanged `block_states` prefixes into logical views and freeing checkpoints via reference counting during reverse while preserving exact FP32 addition order.
  - `projected_loss_and_grad`: Eagerly tiles `lm_head` + `fused_softcap_cross_entropy` in `256`-token chunks outside `mx.vjp`, keeping 200K-vocabulary logit scratch flat at `+0.19 GiB` (`121×` less than unfused FP32 logits) even on `4,096`-token all-token continued pretraining.
  - `checkpoint_training_layers`: Deterministic per-call dropout key replay across rematerialized and multi-chunk layers.
  - `ordered_expert_inputs` & `accumulate_projection_inputs`: Deterministic FP32 adjoint accumulation order.
- **`inkling_mlx_training.patches`**: Idempotent `enable_training_patches`, `disable_training_patches`, and `training_patches` context manager with automatic rollback on setup errors.

## Requirements

- Apple Silicon Mac (tested on M4 Max, macOS 26.6.2; 64 GB unified memory suffices for up to 12K tokens)
- Python 3.11+
- `mlx>=0.32.4`
- `mlx-lm` with Inkling 2 Mini support (tested against [ml-explore/mlx-lm PR #2086](https://github.com/ml-explore/mlx-lm/pull/2086) / commit `0c4c99192230f1943dd468d297f0b8a64ae7b7c2`)

```sh
pip install -e .
```

## Quick start

```python
import mlx.core as mx
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from inkling_mlx_training import staged_grad, training_patches

mx.disable_compile()
# Raise MLX's buffer recycling cache above the transient ~10-15 GiB working set
# to avoid Metal heap allocator thrash across 48 layer visits (use 2-8 GiB on smaller Macs).
mx.set_cache_limit(32 * 1024**3)

model, tokenizer = load("thinkingmachines/Inkling-2-Mini")
model.freeze()

lora_config = {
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
linear_to_lora_layers(model, 24, lora_config)
model.train()

# Important: MLX AdamW defaults to bias_correction=False.
# Enable bias_correction=True so short warmups behave as expected.
optimizer = optim.AdamW(
    learning_rate=2e-4,
    betas=[0.9, 0.95],
    eps=1e-8,
    weight_decay=0.0,
    bias_correction=True,
)

tokens = mx.array([tokenizer.encode("Your training sequence here...")], dtype=mx.int32)

with training_patches(model, moe_chunk_size=0):
    (loss, count), grads = staged_grad(model, tokens, start=1, loss_chunk_size=256)
    clipped, grad_norm = optim.clip_grad_norm(grads, 1.0)
    optimizer.update(model, clipped)
    mx.eval(loss, count, model.trainable_parameters(), optimizer.state, grad_norm)
```

Run the synthetic benchmark:

```sh
python examples/benchmark_synthetic.py --seq-len 4096 --supervised-tokens 512 --run-optimizer
```

Run the standalone unit tests (all Metal forward/VJP operators, tiled loss head, input/trainable guards, patch rollback, and `staged_grad` parity):

```sh
python -m unittest discover -s tests -v
```

## Operational caveats

1. **Tune `mx.set_cache_limit(...)` for unified RAM size**: Capping MLX's Metal buffer cache at `2 GiB` when transient working buffers span `10–15 GiB` adds `~16 s` of allocator thrash per `11.6K`-token step. Setting `32 GiB` on 64–128 GB Macs eliminates that overhead bit-for-bit.
2. **Enable `bias_correction=True` in `mlx.optimizers.AdamW`**: MLX `0.32.4` defaults to `bias_correction=False` and `betas=[0.9, 0.999]`, which inflates the effective learning rate by `5.44×–6.57×` during short warmups.
3. **Do not call `LoRASwitchLinear.fuse()` on NVFP4 experts**: On `mlx-lm` commit `0c4c99192230`, `LoRASwitchLinear.fuse()` omits NVFP4 `global_scale` during dequantize/requantize. Load trained adapters unfused alongside the native fused inference kernels (`_use_kernels = True`), which reproduces exact `0.0` maximum logit difference on reload.

## Upstream contribution plan

At the time of this release, `ml-explore/mlx-lm` [PR #2061](https://github.com/ml-explore/mlx-lm/pull/2061) and [PR #2086](https://github.com/ml-explore/mlx-lm/pull/2086) skip Inkling's custom Metal kernels during training because they lack VJP implementations. We are releasing this standalone package immediately for the community and intend to contribute the differentiable kernels and NVFP4 `LoRASwitchLinear.fuse()` fix upstream once the base Inkling PRs merge.

## License

Apache License 2.0. See [LICENSE](LICENSE).
