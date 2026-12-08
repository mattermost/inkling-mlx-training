# Technical Appendix & Benchmarks

Detailed hardware measurements, kernel profiles, tile sweeps, and numerical verification for `inkling-mlx-training` on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

## Test environment

- **Hardware**: MacBook Pro, Apple M4 Max (40 GPU cores, 128 GB unified memory, `107.52 GiB` max recommended working set, macOS `26.6.2`)
- **Software**: Python `3.12.10`, `mlx==0.32.4`, `transformers==5.19.0`, `mlx-lm` commit `0c4c99192230f1943dd468d297f0b8a64ae7b7c2`
- **Model pin**: `thinkingmachines/Inkling-2-Mini` (`ed40e7da625f594fc9c4990f5f66be24873c22d7`, `18.24 GiB` resident weights at rest)
- **Architecture**: hidden size `2,304`, `24` physical layers (`layers 6–17` looped 3× for `48` logical layer visits: `40` sliding visits with `window=1024` and `8` full visits with `window=0`), `24` query heads, `8` KV heads, head dim `128`, relative bias extent `1,024`, `128` routed experts (`8` active per token, intermediate size `1,152`)

All throughput benchmarks below use synthetic prose fixtures.

## 0. Memory and throughput progression (`Inkling-2-Mini` on M4 Max 128 GB)

| Configuration | Description | 4,096 tokens | 8,192 tokens | ~12K tokens (`11,614` / `12,198`) |
| --- | --- | ---: | ---: | ---: |
| Stock MLX | Unfused reference ops (no staging) | 49.44 GiB | 104.43 GiB | **119.08 GiB** *(aborted past 115 GiB limit)* |
| Disk-staged baseline | Visit-by-visit disk checkpoints (`1.35%` `q+o` LoRA) | 48.35 s, 44.26 GiB + ~18 GiB SSD | — | 205.11–220 s, 72.34–75.15 GiB + 52–55 GiB SSD |
| Initial Metal kernels | FlashAttention + SwiGLU/depth-attn + in-memory staging (`1.35%` LoRA, `cache=2 GiB`) | 17.14 s, 24.02 GiB, 0 SSD | — | 58.45–61.71 s, 31.36–33.94 GiB, 0 SSD |
| Full Metal kernels | Fast BF16 attention bwd + fused non-GEMM ops + `cache=32 GiB` + tiled loss (`99.88%` LoRA) | **15.55 s, 23.70 GiB, 0 SSD** | — | **48.94 s, 31.62 GiB, 0 SSD** (`11,614` tok) |

### End-to-end workloads with expanded LoRA (`99.88%` of LoRA-capable layer weights)

Adapter layout: `rank = 4`, `scale = 4.0`, `dropout = 0.05` across all 24 physical layers on `self_attn.{q,k,v,o,gate,r}_proj` and `mlp.experts.{gate_up,down}_proj` (`384` trainable tensors, `101.54M` total / `8.64M` active parameters).

The "Initial Metal kernels" column uses `cache_limit = 2 GiB`, `moe_chunk_size = 2048`, and an unfused full-span `lm_head` loss; "Current default" enables `cache_limit = 32 GiB`, `moe_chunk_size = 0`, fast BF16 attention backward, fused non-GEMM Metal kernels, and `loss_chunk_size = 256`:

| Workload (`seq_len`, supervised span) | Initial Metal kernels | Current default | Speedup | Peak MLX delta |
| --- | ---: | ---: | ---: | ---: |
| Short span (`L = 4,096`, `sup = 512`) | 21.15 s (25.05 GiB) | **15.55 s** (263.5 tok/s, **23.70 GiB**) | 1.36× | -1.35 GiB |
| All-token CPT (`L = 4,096`, `sup = 4,095`) | +22.98 GiB head spike | **16.48 s** (248.6 tok/s, **23.70 GiB**) | — | +0.00 GiB vs. `sup = 512` |
| Thinking SFT (`L = 5,500`, `sup = 1,536`) | 31.64 s (27.04 GiB) | **21.96 s** (250.5 tok/s, **25.10 GiB**) | 1.44× | -1.94 GiB |
| Max length (`L = 11,614`, `sup = 512`) | 72.27 s (35.29 GiB) | **48.94 s** (237.3 tok/s, **31.62 GiB**) | 1.48× | -3.67 GiB |

Swap delta was `+0.0 MiB` across every run.

## 1. Measured M4 Max GEMM ceilings (`mlx==0.32.4`)

| Shape | FP32 | BF16 | FP16 |
| --- | ---: | ---: | ---: |
| Attention-shaped `(24, 2048, 128) @ (24, 128, 2048)` | 6.38 TFLOP/s | 11.30 TFLOP/s | 13.48 TFLOP/s |
| Square `(4096, 4096)` | 13.17 TFLOP/s | 14.68 TFLOP/s | 14.63 TFLOP/s |

Metal `simdgroup_float8x8`, `simdgroup_bfloat8x8`, and `simdgroup_half8x8` execute natively on M4 Max.

## 2. Single-layer `.vjp` inner `mx.eval(dy)` penalty

Isolated measurement on `SlidingDecoderLayer` (`L = 11,614`, stubbed attention, `mx.disable_compile()`):

| Configuration | Single-layer VJP time | Peak MLX memory | Delta above 18.23 GiB weights |
| --- | ---: | ---: | ---: |
| Without `mx.eval(dy)` inside `.vjp` | 668.8 ms | 29.18 GiB | +10.95 GiB |
| With `mx.eval(dy)` inside `.vjp` | 6,392.8 ms (9.5× slower) | 62.60 GiB | +44.37 GiB (+33.42 GiB extra) |

Evaluating or saving `dy` inside an `@mx.custom_function`'s `.vjp` callback forces MLX to materialize the full upstream forward and backward graph while the autograd tracer holds strong references to intermediate buffers.

## 3. Metal buffer cache limit (`mx.set_cache_limit`)

When transient working buffers per step span `10–15 GiB`, capping MLX's Metal buffer recycling cache at `2 GiB` forces repeated heap allocations and deallocations across all 48 layer visits. Raising `mx.set_cache_limit` from `2 GiB` to `32 GiB` alongside `moe_chunk_size = 0` reduced an `L = 11,614` expanded-LoRA step from `75.52 s` to `58.91 s` (`1.28×` faster, bit-exact) with zero kernel changes.

## 4. Metal FlashAttention-2 kernel throughput (`L = 11,614`, BF16)

First Metal pass (per-kernel breakdown against M4 Max GEMM ceilings):

| Attention kernel (`L = 11,614`, BF16) | Sliding (`window=1024`) | Full (`window=0`) | Full achieved throughput |
| --- | ---: | ---: | ---: |
| Forward (`FP16` MMA, `BK_TILE=16`) | 15.0 ms | 81.6 ms | 10.16 TFLOP/s (75% of FP16 ceiling) |
| Backward `dq + drel` (`BF16` MMA, `BK_TILE=16`) | 44.5 ms | 218.1 ms | 5.70 TFLOP/s (50% of BF16 ceiling) |
| Backward `dk + dv` (`BF16` MMA, `BK=32, BQ_TILE=16`) | 65.3 ms | 355.7 ms | 4.66 TFLOP/s (41% of BF16 ceiling) |

Combined forward + backward latency after adding the optimized BF16 backward kernels (`_bwd_dq_tgmem_kernel` staging `Q`/`dO` in `25.5 KiB` of threadgroup memory with reverse LPT scheduling + `_bwd_dkdv_splitsg_kernel` pairing simdgroups in `19.625 KiB` to halve accumulators from `32` to `16`):

| Attention kernel configuration (`L = 11,614`, BF16, fwd + bwd) | Sliding (`window=1024`) | Full (`window=0`) | All 48 visits |
| --- | ---: | ---: | ---: |
| Generic (`K`/`V` in threadgroup memory) | 129.9 ms | 686.1 ms | ~10.7 s |
| Fast BF16 (`TGMEM` `bwd_dq` + split-SG `bwd_dkdv`) | **80.58 ms** (1.61×) | **415.04 ms** (1.65×) | **~6.5 s** |

Key Apple GPU kernel tuning observations:
- Storing `K` and `V` fragments in registers alongside `dk_acc` and `dv_acc` across `D = 128` caused heavy register spilling (`997.3 ms` for full `dk + dv` at `L = 11,614`). Moving `K`/`V` tiles to threadgroup memory and parallelizing across all `24` query heads cut full `dk + dv` by `2.8×` (`355.7 ms`), and splitting `dK`/`dV` across paired simdgroups brought combined full fwd+bwd down to `415.04 ms`.
- Increasing `BK_TILE` from `16` to `32` regressed `bwd_dq` (`218.1 ms` → `335.5 ms`) by pushing register count past the occupancy cliff.
- Across all `48` visits at `L = 11,614`, total attention forward plus backward dropped from `~80+ s` in unfused MLX to `~6.5 s`.

## 5. Sub-module fusion, MoE chunking, and 200K-vocab tiled loss head

At `L = 11,614`, each visit routes `92,912` token-expert slots (`11,614 × 8`):

| Sub-module (fwd + VJP at `L = 11,614`) | Reference MLX | Fused / chunked | Improvement |
| --- | ---: | ---: | ---: |
| `SoftcappedSwiGLU` (interleaved gate/up) | 150.1 ms, +5.58 GiB | 26.1 ms, +0.60 GiB | 5.7× faster, -4.98 GiB |
| `depth_attention` (`K=3, Q=4, D=2304`) | 53.1 ms, +2.00 GiB | 25.9 ms, +1.20 GiB | 2.1× faster, -0.80 GiB |
| `SparseMoeBlock` (`moe_chunk_size=2048`) | 399.0 ms, +6.34 GiB | 391.6 ms, +1.49 GiB | -4.85 GiB peak |

Additional fused Metal kernels (`gather_ordered_inputs`, `scatter_weighted_sum`, `short_convolution_k4`, `dynamic_short_convolution_k4`, `l2_clip_fused`, `mg_tanh_blend`, and `attn_gate_mul`) eliminate the remaining non-GEMM intermediate buffers across all 48 visits (`~380 MB` per short convolution call, `214 MB` per `MessageGate` concatenation).

### Isolated `lm_head` + softcap + cross-entropy (`span = 4,096`, `unpadded_vocab_size = 200,058`)

| Loss head path (`span = 4,096`, BF16 hidden) | Wall time | Peak MLX delta | Parity vs. unfused |
| --- | ---: | ---: | ---: |
| Unfused full-span FP32 logits | 888.8 ms | +22.98 GiB | reference |
| Fused full-span (`fused_softcap_cross_entropy`) | 602.5 ms (1.48×) | +1.55 GiB | `loss_diff = 0.0`, `dh_rel = 3.7e-5` |
| Eagerly tiled + fused (`projected_loss_and_grad`, `chunk = 256`) | 622.3 ms (1.43×) | **+0.19 GiB** (121× less) | `loss_diff = 0.0`, `dh_rel = 3.7e-5` |

Vocabulary logit scratch stays bounded at `+0.19 GiB` per 256-token tile across `span = 175..4,096`. Because `mx.eval()` between loop iterations inside an `@mx.custom_function` or `.vjp` does not flush intermediates while `mx.vjp` traces a graph (spiking naive in-trace chunking to `+64.35 GiB`), `projected_loss_and_grad` runs its tile loop outside `mx.vjp` and evaluates each `(loss_part, dh_tile)` eagerly before handing `dh_full` to `staged_grad`.

## 6. `mx.compile` and MoE chunking sweep (`L = 11,614`, starter `q+o` LoRA, `cache = 2 GiB`)

| `mx.compile` | `moe_chunk_size` | Wall time | Speedup vs. 205.11 s | Peak MLX | Active MLX | Swap delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disabled | 2,048 | 61.71 s | 3.32× | 31.36 GiB | 18.24 GiB | +0.0 MiB |
| Enabled | 2,048 | 62.08 s | 3.30× | 31.36 GiB | 18.24 GiB | +0.0 MiB |
| Enabled | 4,096 | 62.57 s | 3.28× | 32.18 GiB | 18.24 GiB | +0.0 MiB |
| Enabled | 1,024 | 61.80 s | 3.32× | 31.36 GiB | 18.24 GiB | +0.0 MiB |
| Enabled | 0 (unchunked) | 59.72 s | 3.43× | 33.94 GiB | 18.24 GiB | +0.0 MiB |
| Disabled | 0 (unchunked) | 58.45 s | 3.51× | 33.94 GiB | 18.24 GiB | +0.0 MiB |

Keeping `mx.disable_compile()` gives identical or better wall time because the major attention and non-GEMM hotspots are fused in Metal. With the fused MoE gather/scatter kernels and `32 GiB` cache limit, `moe_chunk_size = 0` now stays at `31.62 GiB` even with expanded `99.88%` LoRA at `L = 11,614`; `moe_chunk_size = 2048` remains available as a memory cap on tighter setups.

## 7. Numerical verification summary

1. **Operator forward and VJP accuracy:**
   - FlashAttention (`FP32`, `D = 8`, windows `0, 7, 24`): output max abs `3.58e-7` to `4.77e-7`, gradient max abs `5.36e-7` to `7.15e-7`.
   - FlashAttention (`FP32`, `D = 128`, windows `0, 32`): output max abs `8.35e-7` to `9.54e-7`, gradient max abs `4.05e-6` to `4.29e-6`.
   - FlashAttention BF16 fast backward (`TGMEM` `bwd_dq` + split-SG `bwd_dkdv`, `D = 128`): fwd relative `< 5e-3`, all 5 input VJPs `< 1e-2` vs. reference.
   - `softcapped_swiglu_interleaved` (`BF16`): forward relative `1.29e-6`, VJP relative `2.08e-7`.
   - `depth_attention` (`FP32`): forward `1.76e-7`, `db = 5.11e-7`, `dp = 5.47e-7`, `dq = 9.34e-7`.
   - `fast_training_router`: forward `0.0`, VJP `6.04e-10`.
   - Fused non-GEMM kernels (`gather_ordered_inputs`, `scatter_weighted_sum`, `short_convolution_k4`, `dynamic_short_convolution_k4`, `l2_clip_fused`, `mg_tanh_blend`, `attn_gate_mul`, `fused_softcap_cross_entropy`): all verified against unfused reference FWD/VJP within tight tolerances (`1e-4` to `5e-3` in BF16).
2. **Precision comparison against exact FP32 attention:**
   - Unfused `_attention_reference` (rounds softmax probabilities to 7-bit BF16 before multiplying by `V`): `1.80e-3` single-layer relative error.
   - Metal FlashAttention-2 with FP16 MMA forward + BF16 MMA backward: `4.76e-4` single-layer relative error (`3.8×` more accurate), halving full-model loss error on synthetic prose (`1.32e-2` vs. `2.93e-2`) and raising gradient cosine similarity vs. exact FP32 (`0.9965` vs. `0.9955`).
   - At `L = 4,096`, Metal forward loss (`1.5059`) matched Apple's native inference kernel (`1.5074`) within `0.0015` nats, whereas unfused `_attention_reference` drifted to `1.7487`.
3. **Staged checkpoint equivalence (`L = 160`):**
   - `eval pad=0`, `eval pad=16`, and `train dropout=0.05` (including multi-chunk `moe_chunk_size=128`, FP32 and BF16 LoRA): `loss_delta = 0.0` and `gradient_relative = 0.0`.
4. **End-to-end decoder parity and unfused native reload:**
   - Full optimizer update (4 synthetic prose microbatches, `lr = 2e-4`, `clip = 1.0`): post-update mean loss delta vs. unfused reference `1.63e-4` nats (`3.111611` vs. `3.111774`), accumulated gradient cosine `0.9639`.
   - Full fused kernel set vs. initial Metal decoder (all-attention + MoE LoRA, `L = 156`, `span = 49`): loss delta `6.42e-4` nats (`2.293201` vs. `2.292558`), gradient cosine `0.9670`.
   - Fresh reload with native fused inference kernels (`_use_kernels = True`): `0.0` max weight diff and `0.0` max logit diff.
