# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""Differentiable Metal kernels and memory-bounded helpers for Inkling-2-Mini training on MLX."""

import math
import weakref

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.kernels.common import row_threads, scalar
from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.layers.moe import _scatter_unsort
from mlx_lm.models.inkling2 import layers
from mlx_lm.models.inkling2.kernels import depth_attention as _depth_attention_fwd

_ORIG_DEPTH_ATTENTION = layers._depth_attention
_ORIG_EXPERTS_CALL = layers.Experts.__call__
_ORIG_ROUTER_CALL = layers.TopKRouter.__call__
_ORIG_MOE_CALL = layers.SparseMoeBlock.__call__
_ORIG_SHORT_CONV_CALL = layers.ShortConvolution.__call__
_ORIG_DYN_SHORT_CONV_CALL = layers.DynamicShortConvolution.__call__
_ORIG_L2_CLIP_CALL = layers.L2Clip.__call__
_ORIG_SCALED_L2_CLIP_CALL = layers.ScaledL2Clip.__call__
_ORIG_MESSAGE_GATE_CALL = layers.MessageGate.__call__
_ORIG_ATTEND = layers.Attention._attend

_SWIGLU_INTERLEAVED_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    if (idx >= n_elems[0]) return;
    size_t i = size_t(idx);
    float g = float(gate_up[2 * i]);
    float u = float(gate_up[2 * i + 1]);
    float gc = metal::tanh(g * inv_gcap) * gcap;
    float uc = metal::tanh(u * inv_ucap) * ucap;
    float s = 1.0f / (1.0f + metal::exp(-g));
    out[i] = T(gc * s * uc);
"""

_SWIGLU_INTERLEAVED_BWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    if (idx >= n_elems[0]) return;
    size_t i = size_t(idx);
    float g = float(gate_up[2 * i]);
    float u = float(gate_up[2 * i + 1]);
    float d = float(dy[i]);
    float tg = metal::tanh(g * inv_gcap);
    float tu = metal::tanh(u * inv_ucap);
    float gc = tg * gcap;
    float uc = tu * ucap;
    float s = 1.0f / (1.0f + metal::exp(-g));
    dgate_up[2 * i] = T(d * uc * s * ((1.0f - tg * tg) + gc * (1.0f - s)));
    dgate_up[2 * i + 1] = T(d * gc * s * (1.0f - tu * tu));
"""

_DEPTH_ATTN_BWD_SOURCE = """
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float acc[N * Q];
    float dp[N * Q];
    for (int i = 0; i < N * Q; i++) {
        acc[i] = 0.0f;
        dp[i] = 0.0f;
    }
    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            float dv = dout[(size_t(row) * Q + j) * D + d];
            for (int i = 0; i < N; i++) {
                acc[i * Q + j] += x[i] * qv;
                dp[i * Q + j] += x[i] * dv;
            }
        }
    }

    threadgroup float buf1[N * Q][TG / 32];
    threadgroup float buf2[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float v1 = simd_sum(acc[i]);
        float v2 = simd_sum(dp[i]);
        if (lane == 0) {
            buf1[i][sg] = v1;
            buf2[i][sg] = v2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[N * Q];
    float dpw[N * Q];
    for (int i = 0; i < N * Q; i++) {
        float t1 = 0.0f;
        float t2 = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            t1 += buf1[i][s];
            t2 += buf2[i][s];
        }
        w[i] = t1 * scale;
        dpw[i] = t2;
    }

    float ds[N * Q];
    for (int j = 0; j < Q; j++) {
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            m = max(m, w[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] = metal::exp(w[i * Q + j] - m);
            z += w[i * Q + j];
        }
        float dot_wdp = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] /= z;
            dot_wdp += w[i * Q + j] * dpw[i * Q + j];
        }
        for (int i = 0; i < N; i++) {
            ds[i * Q + j] = w[i * Q + j] * (dpw[i * Q + j] - dot_wdp) * scale;
        }
    }
    if (tid == 0) {
        for (int i = 0; i < N * Q; i++) {
            ds_out[size_t(row) * (N * Q) + i] = ds[i];
        }
    }

    for (int d = tid; d < D; d += TG) {
        float qv[Q];
        float dv[Q];
        for (int j = 0; j < Q; j++) {
            qv[j] = queries[j * D + d];
            dv[j] = dout[(size_t(row) * Q + j) * D + d];
        }
        for (int i = 0; i < N; i++) {
            float g = 0.0f;
            for (int j = 0; j < Q; j++) {
                g += w[i * Q + j] * dv[j] + ds[i * Q + j] * qv[j];
            }
            if (i < K) {
                dblocks[(size_t(i) * rows + row) * D + d] = g;
            } else {
                dpartial[size_t(row) * D + d] = g;
            }
        }
    }
"""

_GATHER_ORDERED_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint slots = dims[0];
    uint D = dims[1];
    uint K = dims[2];
    if (idx >= slots * D) return;
    uint slot = idx / D;
    uint d = idx - slot * D;
    uint tok = order[slot] / K;
    out[size_t(slot) * D + d] = x[size_t(tok) * D + d];
"""

_GATHER_ORDERED_BWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint n_tok = dims[0];
    uint D = dims[1];
    uint K = dims[2];
    if (idx >= n_tok * D) return;
    uint tok = idx / D;
    uint d = idx - tok * D;
    float acc = 0.0f;
    size_t base = size_t(tok) * K;
    for (uint k = 0; k < K; ++k) {
        uint slot = inv_order[base + k];
        acc += float(dy[size_t(slot) * D + d]);
    }
    dx[size_t(tok) * D + d] = T(acc);
"""

_SCATTER_WSUM_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint n_tok = dims[0];
    uint D = dims[1];
    uint K = dims[2];
    if (idx >= n_tok * D) return;
    uint tok = idx / D;
    uint d = idx - tok * D;
    float acc = 0.0f;
    size_t base = size_t(tok) * K;
    for (uint k = 0; k < K; ++k) {
        uint slot = inv_order[base + k];
        acc += float(y_sorted[size_t(slot) * D + d]) * weights[base + k];
    }
    out[size_t(tok) * D + d] = T(acc);
"""

_SCATTER_WSUM_BWD_X_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint slots = dims[0];
    uint D = dims[1];
    uint K = dims[2];
    if (idx >= slots * D) return;
    uint slot = idx / D;
    uint d = idx - slot * D;
    uint orig = order[slot];
    uint tok = orig / K;
    dx_sorted[size_t(slot) * D + d] = T(float(dy[size_t(tok) * D + d]) * weights[orig]);
"""

_SCATTER_WSUM_BWD_W_SOURCE = """
    uint slot = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint D = dims[1];
    uint K = dims[2];
    uint orig = order[slot];
    uint tok = orig / K;
    float acc = 0.0f;
    size_t y_base = size_t(slot) * D;
    size_t dy_base = size_t(tok) * D;
    for (uint d = tid; d < D; d += 128) {
        acc += float(y_sorted[y_base + d]) * float(dy[dy_base + d]);
    }
    float s = simd_sum(acc);
    threadgroup float buf[4];
    if (lane == 0) buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        dw[orig] = buf[0] + buf[1] + buf[2] + buf[3];
    }
"""

_SHORT_CONV_K4_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint B = dims[0];
    uint L = dims[1];
    uint C = dims[2];
    if (idx >= B * L * C) return;
    uint c = idx % C;
    uint tmp = idx / C;
    uint t = tmp % L;
    uint b = tmp / L;
    size_t row_base = size_t(b) * L;
    // Match ShortConvolution: conv runs in weight dtype, residual added in FP32.
    T conv_acc = T(0.0f);
    for (uint lag = 0; lag < 4; ++lag) {
        if (t >= lag) {
            conv_acc += x[(row_base + (t - lag)) * C + c] * w[size_t(c) * 4 + (3 - lag)];
        }
    }
    float res = float(x[(row_base + t) * C + c]);
    out[idx] = T((float(conv_acc) + res) * inv_scale[0]);
"""

_SHORT_CONV_K4_BWD_X_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint B = dims[0];
    uint L = dims[1];
    uint C = dims[2];
    if (idx >= B * L * C) return;
    uint c = idx % C;
    uint tmp = idx / C;
    uint t = tmp % L;
    uint b = tmp / L;
    size_t row_base = size_t(b) * L;
    float acc = float(dy[(row_base + t) * C + c]);
    for (uint lag = 0; lag < 4; ++lag) {
        uint t2 = t + lag;
        if (t2 < L) {
            acc += float(dy[(row_base + t2) * C + c]) * float(w[size_t(c) * 4 + (3 - lag)]);
        }
    }
    dx[idx] = T(acc * inv_scale[0]);
"""

_DYN_SHORT_CONV_K4_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint B = dims[0];
    uint L = dims[1];
    uint C = dims[2];
    uint H = dims[3];
    if (idx >= B * L * C) return;
    uint c = idx % C;
    uint tmp = idx / C;
    uint t = tmp % L;
    uint b = tmp / L;
    uint hd = C / H;
    uint h = c / hd;
    size_t row_base = size_t(b) * L;
    size_t dw_base = ((row_base + t) * H + h) * 4;
    float acc = float(x[(row_base + t) * C + c]);
    for (uint lag = 0; lag < 4; ++lag) {
        if (t >= lag) {
            float w = float(sw[size_t(lag) * C + c]) + dw[dw_base + lag];
            acc += float(x[(row_base + (t - lag)) * C + c]) * w;
        }
    }
    out[idx] = T(acc * 0.3333333333333333f);
"""

_DYN_SHORT_CONV_K4_BWD_X_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint B = dims[0];
    uint L = dims[1];
    uint C = dims[2];
    uint H = dims[3];
    if (idx >= B * L * C) return;
    uint c = idx % C;
    uint tmp = idx / C;
    uint t = tmp % L;
    uint b = tmp / L;
    uint hd = C / H;
    uint h = c / hd;
    size_t row_base = size_t(b) * L;
    float acc = float(dy[(row_base + t) * C + c]);
    for (uint lag = 0; lag < 4; ++lag) {
        uint t2 = t + lag;
        if (t2 < L) {
            size_t dw_base = ((row_base + t2) * H + h) * 4;
            float w = float(sw[size_t(lag) * C + c]) + dw[dw_base + lag];
            acc += float(dy[(row_base + t2) * C + c]) * w;
        }
    }
    dx[idx] = T(acc * 0.3333333333333333f);
"""

_DYN_SHORT_CONV_K4_BWD_DW_SOURCE = """
    uint bth = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint L = dims[1];
    uint C = dims[2];
    uint H = dims[3];
    uint hd = C / H;
    uint h = bth % H;
    uint tmp = bth / H;
    uint t = tmp % L;
    uint b = tmp / L;
    size_t row_base = size_t(b) * L;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint d = tid; d < hd; d += 64) {
        uint c = h * hd + d;
        float g = float(dy[(row_base + t) * C + c]) * 0.3333333333333333f;
        acc0 += g * float(x[(row_base + t) * C + c]);
        if (t >= 1) acc1 += g * float(x[(row_base + t - 1) * C + c]);
        if (t >= 2) acc2 += g * float(x[(row_base + t - 2) * C + c]);
        if (t >= 3) acc3 += g * float(x[(row_base + t - 3) * C + c]);
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    threadgroup float sh[4][2];
    if (lane == 0) {
        sh[0][sg] = s0;
        sh[1][sg] = s1;
        sh[2][sg] = s2;
        sh[3][sg] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        ddw[size_t(bth) * 4 + tid] = sh[tid][0] + sh[tid][1];
    }
"""

_L2_CLIP_FWD_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint H = dims[0];
    uint D = dims[1];
    uint head = row % H;
    size_t base = size_t(row) * D;
    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32) {
        float sc = HAS_SCALE ? float(scale[head * D + d]) : 1.0f;
        float v = float(x[base + d]) * sc;
        sum_sq += v * v;
    }
    float norm = metal::sqrt(simd_sum(sum_sq));
    float factor = metal::min(threshold[0] / (norm + 1e-6f), 1.0f);
    for (uint d = lane; d < D; d += 32) {
        float sc = HAS_SCALE ? float(scale[head * D + d]) : 1.0f;
        out[base + d] = T(float(x[base + d]) * sc * factor);
    }
"""

_L2_CLIP_BWD_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint H = dims[0];
    uint D = dims[1];
    uint head = row % H;
    size_t base = size_t(row) * D;
    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (uint d = lane; d < D; d += 32) {
        float sc = HAS_SCALE ? float(scale[head * D + d]) : 1.0f;
        float s = float(x[base + d]) * sc;
        sum_sq += s * s;
        dot += float(dy[base + d]) * s;
    }
    float norm = metal::sqrt(simd_sum(sum_sq));
    float tot_dot = simd_sum(dot);
    float thresh = threshold[0];
    float inv_denom = 1.0f / (norm + 1e-6f);
    float ratio = thresh * inv_denom;
    bool clipped = ratio < 1.0f;
    float coeff = clipped ? (thresh * inv_denom * inv_denom / metal::max(norm, 1e-12f)) * tot_dot : 0.0f;
    for (uint d = lane; d < D; d += 32) {
        float sc = HAS_SCALE ? float(scale[head * D + d]) : 1.0f;
        float g = float(dy[base + d]);
        float ds = clipped ? (ratio * g - coeff * (float(x[base + d]) * sc)) : g;
        dx[base + d] = T(ds * sc);
    }
"""

_MG_TANH_BLEND_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint n = dims[0];
    uint D = dims[1];
    if (idx >= n) return;
    uint tok = idx / D;
    uint d = idx - tok * D;
    size_t fm_base = size_t(tok) * (2 * D);
    float fg = metal::tanh(fm[fm_base + d]);
    float mg = metal::tanh(fm[fm_base + D + d]);
    out[idx] = (1.0f - fg) * h[idx] + mg * m[idx];
"""

_MG_TANH_BLEND_BWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint n = dims[0];
    uint D = dims[1];
    if (idx >= n) return;
    uint tok = idx / D;
    uint d = idx - tok * D;
    size_t fm_base = size_t(tok) * (2 * D);
    float fg = metal::tanh(fm[fm_base + d]);
    float mg = metal::tanh(fm[fm_base + D + d]);
    float g = dout[idx];
    dfm[fm_base + d] = -g * h[idx] * (1.0f - fg * fg);
    dfm[fm_base + D + d] = g * m[idx] * (1.0f - mg * mg);
    dh[idx] = g * (1.0f - fg);
    dm[idx] = g * mg;
"""

_ATTN_GATE_FWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    if (idx >= n_elems[0]) return;
    float xv = float(x[idx]);
    float gv = float(g[idx]);
    float s = 1.0f / (1.0f + metal::fast::exp(-gv));
    out[idx] = T(xv * s);
"""

_ATTN_GATE_BWD_SOURCE = """
    uint idx = thread_position_in_grid.x;
    if (idx >= n_elems[0]) return;
    float xv = float(x[idx]);
    float gv = float(g[idx]);
    float dv = float(dout[idx]);
    float s = 1.0f / (1.0f + metal::fast::exp(-gv));
    dx[idx] = T(dv * s);
    dg[idx] = T(dv * xv * s * (1.0f - s));
"""

_SOFTCAP_CE_FWD_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = dims[0];
    float cap = caps[0];
    float inv_cap = caps[1];
    size_t base = size_t(row) * V;

    float local_max = -INFINITY;
    for (uint j = tid; j < V; j += 256) {
        float v = metal::tanh(float(logits[base + j]) * inv_cap) * cap;
        local_max = metal::max(local_max, v);
    }
    float sg_max = simd_max(local_max);
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];
    if (lane == 0) sh_max[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = -INFINITY;
    for (uint s = 0; s < 8; ++s) row_max = metal::max(row_max, sh_max[s]);

    float local_sum = 0.0f;
    for (uint j = tid; j < V; j += 256) {
        float v = metal::tanh(float(logits[base + j]) * inv_cap) * cap;
        local_sum += metal::fast::exp(v - row_max);
    }
    float sg_sum = simd_sum(local_sum);
    if (lane == 0) sh_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8; ++s) total += sh_sum[s];
        float row_lse = row_max + metal::log(total);
        int tgt_raw = targets[row];
        bool valid = (tgt_raw >= 0 && uint(tgt_raw) < V);
        float tgt_v = valid
            ? metal::tanh(float(logits[base + uint(tgt_raw)]) * inv_cap) * cap
            : 0.0f;
        lse[row] = row_lse;
        loss[row] = valid ? (row_lse - tgt_v) : NAN;
    }
"""

_SOFTCAP_CE_BWD_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint V = dims[0];
    float cap = caps[0];
    float inv_cap = caps[1];
    float row_lse = lse[row];
    float g = dloss[row];
    int tgt_raw = targets[row];
    bool valid = (tgt_raw >= 0 && uint(tgt_raw) < V);
    uint tgt = valid ? uint(tgt_raw) : V;
    size_t base = size_t(row) * V;

    for (uint j = tid; j < V; j += 256) {
        float th = metal::tanh(float(logits[base + j]) * inv_cap);
        float p = metal::fast::exp(th * cap - row_lse);
        float dp = p - (j == tgt ? 1.0f : 0.0f);
        dlogits[base + j] = T(dp * (1.0f - th * th) * g);
    }
"""

_swiglu_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_softcapped_swiglu_fwd",
    input_names=["gate_up", "gcap", "inv_gcap", "ucap", "inv_ucap", "n_elems"],
    output_names=["out"],
    source=_SWIGLU_INTERLEAVED_FWD_SOURCE,
)

_swiglu_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_softcapped_swiglu_bwd",
    input_names=["gate_up", "dy", "gcap", "inv_gcap", "ucap", "inv_ucap", "n_elems"],
    output_names=["dgate_up"],
    source=_SWIGLU_INTERLEAVED_BWD_SOURCE,
)

_depth_attn_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_depth_attention_bwd",
    input_names=["blocks", "partial", "queries", "dout", "scale"],
    output_names=["dblocks", "dpartial", "ds_out"],
    source=_DEPTH_ATTN_BWD_SOURCE,
)

_gather_ordered_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_gather_ordered_fwd",
    input_names=["x", "order", "dims"],
    output_names=["out"],
    source=_GATHER_ORDERED_FWD_SOURCE,
)

_gather_ordered_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_gather_ordered_bwd",
    input_names=["dy", "inv_order", "dims"],
    output_names=["dx"],
    source=_GATHER_ORDERED_BWD_SOURCE,
)

_scatter_wsum_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_scatter_wsum_fwd",
    input_names=["y_sorted", "inv_order", "weights", "dims"],
    output_names=["out"],
    source=_SCATTER_WSUM_FWD_SOURCE,
)

_scatter_wsum_bwd_x_kernel = mx.fast.metal_kernel(
    name="inkling_scatter_wsum_bwd_x",
    input_names=["dy", "order", "weights", "dims"],
    output_names=["dx_sorted"],
    source=_SCATTER_WSUM_BWD_X_SOURCE,
)

_scatter_wsum_bwd_w_kernel = mx.fast.metal_kernel(
    name="inkling_scatter_wsum_bwd_w",
    input_names=["y_sorted", "dy", "order", "dims"],
    output_names=["dw"],
    source=_SCATTER_WSUM_BWD_W_SOURCE,
)

_short_conv_k4_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_short_conv_k4_fwd",
    input_names=["x", "w", "dims", "inv_scale"],
    output_names=["out"],
    source=_SHORT_CONV_K4_FWD_SOURCE,
)

_short_conv_k4_bwd_x_kernel = mx.fast.metal_kernel(
    name="inkling_short_conv_k4_bwd_x",
    input_names=["dy", "w", "dims", "inv_scale"],
    output_names=["dx"],
    source=_SHORT_CONV_K4_BWD_X_SOURCE,
)

_dyn_short_conv_k4_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_dyn_short_conv_k4_fwd",
    input_names=["x", "dw", "sw", "dims"],
    output_names=["out"],
    source=_DYN_SHORT_CONV_K4_FWD_SOURCE,
)

_dyn_short_conv_k4_bwd_x_kernel = mx.fast.metal_kernel(
    name="inkling_dyn_short_conv_k4_bwd_x",
    input_names=["dy", "dw", "sw", "dims"],
    output_names=["dx"],
    source=_DYN_SHORT_CONV_K4_BWD_X_SOURCE,
)

_dyn_short_conv_k4_bwd_dw_kernel = mx.fast.metal_kernel(
    name="inkling_dyn_short_conv_k4_bwd_dw",
    input_names=["x", "dy", "dims"],
    output_names=["ddw"],
    source=_DYN_SHORT_CONV_K4_BWD_DW_SOURCE,
)

_l2_clip_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_l2_clip_fwd",
    input_names=["x", "scale", "dims", "threshold"],
    output_names=["out"],
    source=_L2_CLIP_FWD_SOURCE,
)

_l2_clip_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_l2_clip_bwd",
    input_names=["x", "scale", "dy", "dims", "threshold"],
    output_names=["dx"],
    source=_L2_CLIP_BWD_SOURCE,
)

_mg_tanh_blend_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_mg_tanh_blend_fwd",
    input_names=["fm", "h", "m", "dims"],
    output_names=["out"],
    source=_MG_TANH_BLEND_FWD_SOURCE,
)

_mg_tanh_blend_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_mg_tanh_blend_bwd",
    input_names=["fm", "h", "m", "dout", "dims"],
    output_names=["dfm", "dh", "dm"],
    source=_MG_TANH_BLEND_BWD_SOURCE,
)

_attn_gate_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_attn_gate_fwd",
    input_names=["x", "g", "n_elems"],
    output_names=["out"],
    source=_ATTN_GATE_FWD_SOURCE,
)

_attn_gate_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_attn_gate_bwd",
    input_names=["x", "g", "dout", "n_elems"],
    output_names=["dx", "dg"],
    source=_ATTN_GATE_BWD_SOURCE,
)

_softcap_ce_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_softcap_ce_fwd",
    input_names=["logits", "targets", "dims", "caps"],
    output_names=["loss", "lse"],
    source=_SOFTCAP_CE_FWD_SOURCE,
)

_softcap_ce_bwd_kernel = mx.fast.metal_kernel(
    name="inkling_softcap_ce_bwd",
    input_names=["logits", "targets", "lse", "dloss", "dims", "caps"],
    output_names=["dlogits"],
    source=_SOFTCAP_CE_BWD_SOURCE,
)


def _use_metal():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def softcapped_swiglu_interleaved(gate_up, gate_softcap, up_softcap):
    """Fused softcapped SwiGLU operating directly on interleaved (..., 2*H) gate/up projections."""
    if not _use_metal() or gate_up.size == 0:
        return layers._softcapped_swiglu(
            gate_up[..., 0::2], gate_up[..., 1::2], gate_softcap, up_softcap
        )
    out_shape = gate_up.shape[:-1] + (gate_up.shape[-1] // 2,)
    n_elems = gate_up.size // 2
    n_elems_arr = mx.array([n_elems], dtype=mx.uint32)
    dtype = gate_up.dtype
    gcap = scalar(gate_softcap)
    inv_gcap = scalar(1.0 / gate_softcap)
    ucap = scalar(up_softcap)
    inv_ucap = scalar(1.0 / up_softcap)
    tg = 256
    grid = ((n_elems + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def op(gu):
        return _swiglu_fwd_kernel(
            inputs=[gu, gcap, inv_gcap, ucap, inv_ucap, n_elems_arr],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(gu, dy, output):
        return _swiglu_bwd_kernel(
            inputs=[gu, dy, gcap, inv_gcap, ucap, inv_ucap, n_elems_arr],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[gate_up.shape],
            output_dtypes=[dtype],
        )[0]

    return op(gate_up)


def depth_attention(blocks, partial, queries):
    """Differentiable Metal depth attention over residual block states."""
    if not _use_metal() or blocks.dtype != mx.float32 or partial.dtype != mx.float32:
        return _ORIG_DEPTH_ATTENTION(blocks, partial, queries)
    queries = queries.astype(mx.float32)
    width = partial.shape[-1]
    num_blocks = blocks.shape[0]
    num_queries = queries.shape[0]
    scale = width**-0.5
    tg = row_threads(width)
    rows = partial.size // width

    @mx.custom_function
    def op(b, p, q):
        return _depth_attention_fwd(b, p, q, scale=scale)

    @op.vjp
    def bwd(inputs, dy, output):
        b, p, q = inputs
        db, dp, ds = _depth_attn_bwd_kernel(
            inputs=[b, p, q, dy, scalar(scale)],
            template=[("K", num_blocks), ("D", width), ("Q", num_queries), ("TG", tg)],
            grid=(rows * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[b.shape, p.shape, (rows, num_blocks + 1, num_queries)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        # MLX prunes dq automatically when queries are frozen.
        dq_blocks = (
            ds[:, :num_blocks, :].transpose(1, 2, 0) @ b.reshape(num_blocks, rows, width)
        ).sum(axis=0)
        dq_partial = ds[:, num_blocks, :].T @ p.reshape(rows, width)
        return db, dp, dq_blocks + dq_partial

    return op(blocks, partial, queries)


def fast_training_router(router, hidden_states):
    """Fused Metal top-k routing with exact gradients through the selected sigmoid scores."""
    logits = hidden_states.astype(mx.float32) @ router.weight.T
    top_k = router.top_k
    route_scale = router.routed_scaling_factor
    eps = layers._ROUTER_SCORE_EPS
    bias = router.e_score_correction_bias

    if not _use_metal():
        scores = mx.sigmoid(logits)
        biased = scores + bias
        inds = mx.stop_gradient(mx.argpartition(-biased, kth=top_k - 1, axis=-1)[..., :top_k])
        weights = mx.take_along_axis(scores, inds, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + eps)
        return inds, weights * route_scale

    @mx.custom_function
    def route(x):
        inds, weights = expert_routing(
            x,
            bias,
            top_k=top_k,
            multiplier=1.0,
            score_eps=eps,
            route_scale=route_scale,
        )
        return inds, weights

    @route.vjp
    def bwd(x, cotangents, outputs):
        _, dw = cotangents
        inds, weights = outputs
        selected_logits = mx.take_along_axis(x, inds, axis=-1)
        scores = mx.sigmoid(selected_logits)
        denom = scores.sum(axis=-1, keepdims=True) + eps
        dot = mx.sum(dw * weights, axis=-1, keepdims=True)
        dscores = (dw * route_scale - dot) / denom
        dselected = dscores * scores * (1.0 - scores)
        dx = mx.zeros_like(x)
        return mx.put_along_axis(dx, inds, dselected, axis=-1)

    inds, weights = route(logits)
    return mx.stop_gradient(inds), weights


def gather_ordered_inputs(x, indices):
    """Fused Metal expert gather with atomic-free scatter-add VJP."""
    top_k = indices.shape[-1]
    flat = indices.flatten()
    order = mx.argsort(flat).astype(mx.uint32)
    inv_order = mx.argsort(order).astype(mx.uint32)
    sorted_indices = flat[order]
    d_model = x.shape[-1]
    slots = int(flat.size)

    if not _use_metal() or slots == 0:
        if slots == 0:
            sorted_x = mx.zeros((0, 1, d_model), dtype=x.dtype)
        else:
            sorted_x = x.reshape(-1, d_model)[order // top_k][:, None, :]
        return sorted_x, sorted_indices, inv_order, order

    n_tok = slots // top_k
    dtype = x.dtype
    fwd_dims = mx.array([slots, d_model, top_k], dtype=mx.uint32)
    bwd_dims = mx.array([n_tok, d_model, top_k], dtype=mx.uint32)
    tg = 256
    fwd_grid = ((slots * d_model + tg - 1) // tg * tg, 1, 1)
    bwd_grid = ((n_tok * d_model + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def gather(t):
        return _gather_ordered_fwd_kernel(
            inputs=[t, order, fwd_dims],
            template=[("T", dtype)],
            grid=fwd_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[(slots, 1, d_model)],
            output_dtypes=[dtype],
        )[0]

    @gather.vjp
    def bwd(t, dy, output):
        return _gather_ordered_bwd_kernel(
            inputs=[dy, inv_order, bwd_dims],
            template=[("T", dtype)],
            grid=bwd_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[t.shape],
            output_dtypes=[dtype],
        )[0]

    return gather(x), sorted_indices, inv_order, order


def scatter_weighted_sum(sorted_out, order, inv_order, weights, out_shape):
    """Fused scatter-unsort, FP32 routing-weight multiply, and top-k reduction."""
    top_k = weights.shape[-1]
    d_model = sorted_out.shape[-1]
    slots = int(order.size)
    n_tok = slots // top_k
    dtype = sorted_out.dtype
    w_f32 = weights.astype(mx.float32)

    if not _use_metal() or slots == 0:
        unpacked = _scatter_unsort(sorted_out, inv_order, weights.shape).squeeze(-2)
        return (unpacked.astype(mx.float32) * w_f32[..., None]).sum(axis=-2).astype(dtype)

    fwd_dims = mx.array([n_tok, d_model, top_k], dtype=mx.uint32)
    bwd_dims = mx.array([slots, d_model, top_k], dtype=mx.uint32)
    tg = 256
    fwd_grid = ((n_tok * d_model + tg - 1) // tg * tg, 1, 1)
    bwd_x_grid = ((slots * d_model + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def op(y_sorted, w):
        return _scatter_wsum_fwd_kernel(
            inputs=[y_sorted, inv_order, w, fwd_dims],
            template=[("T", dtype)],
            grid=fwd_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(inputs, dy, output):
        y_sorted, w = inputs
        dx_sorted = _scatter_wsum_bwd_x_kernel(
            inputs=[dy, order, w, bwd_dims],
            template=[("T", dtype)],
            grid=bwd_x_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[y_sorted.shape],
            output_dtypes=[dtype],
        )[0]
        dw = _scatter_wsum_bwd_w_kernel(
            inputs=[y_sorted, dy, order, bwd_dims],
            template=[("T", dtype)],
            grid=(slots * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[w.shape],
            output_dtypes=[mx.float32],
        )[0]
        return dx_sorted, dw

    return op(sorted_out, w_f32)


def short_convolution_k4(hidden_states, weight):
    """Fused Metal ShortConvolution (K=4, uncached, unmasked) with exact VJP."""
    B, L, C = hidden_states.shape
    dtype = hidden_states.dtype
    w_in = weight.reshape(C, 4)
    if w_in.dtype != dtype:
        w_in = w_in.astype(dtype)
    dims = mx.array([B, L, C], dtype=mx.uint32)
    inv_scale = mx.array([1.0 / math.sqrt(5.0)], dtype=mx.float32)
    tg = 256
    grid = ((B * L * C + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def op(x, w):
        return _short_conv_k4_fwd_kernel(
            inputs=[x, w, dims, inv_scale],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(inputs, dy, output):
        x, w = inputs
        dx = _short_conv_k4_bwd_x_kernel(
            inputs=[dy, w, dims, inv_scale],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]
        # Pruned automatically by MLX when conv1d.weight is frozen.
        dy_f = dy.astype(mx.float32) * (1.0 / math.sqrt(5.0))
        x_f = x.astype(mx.float32)
        dw_cols = []
        for k in range(4):
            lag = 3 - k
            if lag == 0:
                dw_cols.append((dy_f * x_f).sum(axis=(0, 1)))
            elif lag < L:
                dw_cols.append((dy_f[:, lag:] * x_f[:, :-lag]).sum(axis=(0, 1)))
            else:
                dw_cols.append(mx.zeros((C,), dtype=mx.float32))
        dw = mx.stack(dw_cols, axis=-1).astype(w.dtype)
        return dx, dw

    return op(hidden_states, w_in)


def _fused_short_conv_call(module, hidden_states, conv_state, conv_mask):
    if (
        not _use_metal()
        or conv_state is not None
        or conv_mask is not None
        or module.kernel_size != 4
        or hidden_states.size == 0
        or module.conv1d.weight.dtype != hidden_states.dtype
    ):
        return _ORIG_SHORT_CONV_CALL(module, hidden_states, conv_state, conv_mask)
    out = short_convolution_k4(hidden_states, module.conv1d.weight)
    window = layers._conv_input(hidden_states, None, None, 4)
    return out, window


def dynamic_short_convolution_k4(hidden_states, dynamic_weights, static_weight):
    """Fused Metal DynamicShortConvolution (K=4, uncached, unmasked) with exact VJP."""
    B, L, C = hidden_states.shape
    H = dynamic_weights.shape[2]
    dtype = hidden_states.dtype
    dims = mx.array([B, L, C, H], dtype=mx.uint32)
    tg = 256
    elem_grid = ((B * L * C + tg - 1) // tg * tg, 1, 1)
    dw_grid = (B * L * H * 64, 1, 1)
    sw_in = static_weight.astype(mx.float32)

    @mx.custom_function
    def op(x, dw, sw):
        return _dyn_short_conv_k4_fwd_kernel(
            inputs=[x, dw, sw, dims],
            template=[("T", dtype)],
            grid=elem_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(inputs, dy, output):
        x, dw, sw = inputs
        dx = _dyn_short_conv_k4_bwd_x_kernel(
            inputs=[dy, dw, sw, dims],
            template=[("T", dtype)],
            grid=elem_grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]
        ddw = _dyn_short_conv_k4_bwd_dw_kernel(
            inputs=[x, dy, dims],
            template=[("T", dtype)],
            grid=dw_grid,
            threadgroup=(64, 1, 1),
            output_shapes=[dw.shape],
            output_dtypes=[mx.float32],
        )[0]
        # Pruned automatically by MLX when static_weight is frozen.
        dy_f = dy.astype(mx.float32) * (1.0 / 3.0)
        x_f = x.astype(mx.float32)
        dsw_rows = []
        for lag in range(4):
            if lag == 0:
                dsw_rows.append((dy_f * x_f).sum(axis=(0, 1)))
            elif lag < L:
                dsw_rows.append((dy_f[:, lag:] * x_f[:, :-lag]).sum(axis=(0, 1)))
            else:
                dsw_rows.append(mx.zeros((C,), dtype=mx.float32))
        dsw = mx.stack(dsw_rows, axis=0).astype(sw.dtype)
        return dx, ddw, dsw

    return op(hidden_states, dynamic_weights, sw_in)


def _fused_dyn_short_conv_call(module, hidden_states, dynamic_input, conv_state, conv_mask):
    if (
        not _use_metal()
        or conv_state is not None
        or conv_mask is not None
        or module.kernel_size != 4
        or hidden_states.size == 0
    ):
        return _ORIG_DYN_SHORT_CONV_CALL(
            module, hidden_states, dynamic_input, conv_state, conv_mask
        )
    B, L, _ = hidden_states.shape
    dw = module.weight_proj(dynamic_input).astype(mx.float32).reshape(B, L, module.num_heads, 4)
    out = dynamic_short_convolution_k4(hidden_states, dw, module.static_weight)
    window = layers._conv_input(hidden_states, None, None, 4)
    return out, window


def l2_clip_fused(hidden_states, scale, threshold):
    """Fused Metal L2Clip / ScaledL2Clip with exact VJP with respect to ``hidden_states``.

    ``scale`` (when provided) must have shape ``(H, D)`` matching the trailing two dimensions
    of ``hidden_states`` and is treated as a frozen constant.
    """
    if not _use_metal() or hidden_states.size == 0:
        return layers._l2_clip(hidden_states, 1.0 if scale is None else scale, threshold)
    D = hidden_states.shape[-1]
    H = hidden_states.shape[-2] if hidden_states.ndim >= 2 else 1
    if scale is not None and tuple(scale.shape) != (H, D):
        raise ValueError(f"Expected scale shape ({H}, {D}), got {tuple(scale.shape)}")
    rows = hidden_states.size // D
    dtype = hidden_states.dtype
    has_scale = 1 if scale is not None else 0
    sc_in = mx.contiguous(scale.astype(mx.float32)) if has_scale else mx.zeros((1,), dtype=mx.float32)
    dims = mx.array([H, D], dtype=mx.uint32)
    thresh_arr = mx.array([float(threshold)], dtype=mx.float32)

    @mx.custom_function
    def op(x):
        return _l2_clip_fwd_kernel(
            inputs=[x, sc_in, dims, thresh_arr],
            template=[("T", dtype), ("HAS_SCALE", has_scale)],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(x, dy, output):
        return _l2_clip_bwd_kernel(
            inputs=[x, sc_in, dy, dims, thresh_arr],
            template=[("T", dtype), ("HAS_SCALE", has_scale)],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    return op(hidden_states)


def _fused_l2_clip_call(module, hidden_states):
    return l2_clip_fused(hidden_states, None, module.threshold)


def _fused_scaled_l2_clip_call(module, hidden_states):
    if tree_flatten(module.trainable_parameters()):
        return _ORIG_SCALED_L2_CLIP_CALL(module, hidden_states)
    return l2_clip_fused(hidden_states, module.scale, module.threshold)


def mg_tanh_blend(fm, hidden_states, message):
    """Fused Metal ``(1 - tanh(f)) * h + tanh(m) * msg`` with exact FP32 VJP."""
    D = hidden_states.shape[-1]
    n = hidden_states.size
    dims = mx.array([n, D], dtype=mx.uint32)
    tg = 256
    grid = ((n + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def op(fm_in, h_in, m_in):
        return _mg_tanh_blend_fwd_kernel(
            inputs=[fm_in, h_in, m_in, dims],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[h_in.shape],
            output_dtypes=[mx.float32],
        )[0]

    @op.vjp
    def bwd(inputs, dout, output):
        fm_in, h_in, m_in = inputs
        return _mg_tanh_blend_bwd_kernel(
            inputs=[fm_in, h_in, m_in, dout, dims],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[fm_in.shape, h_in.shape, m_in.shape],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )

    return op(fm, hidden_states, message)


_MESSAGE_GATE_CACHE_GEN = 0
_MESSAGE_GATE_CACHED_MODULES = weakref.WeakValueDictionary()


def clear_message_gate_cache():
    """Invalidate and release packed weight caches on all MessageGate instances."""
    global _MESSAGE_GATE_CACHE_GEN
    _MESSAGE_GATE_CACHE_GEN += 1
    for module in list(_MESSAGE_GATE_CACHED_MODULES.values()):
        module.__dict__.pop("_fused_mg_cache", None)
    _MESSAGE_GATE_CACHED_MODULES.clear()


def _message_gate_packed_weights(module):
    w_down = module.down_proj.weight
    w_fg = module.forget_gate_proj.weight
    w_mg = module.message_gate_proj.weight
    key = (_MESSAGE_GATE_CACHE_GEN, id(w_down), id(w_fg), id(w_mg))
    cached = module.__dict__.get("_fused_mg_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    D = w_fg.shape[0]
    w_dh = mx.contiguous(w_down[:, :D].T)
    w_dm = mx.contiguous(w_down[:, D:].T)
    w_fm_t = mx.contiguous(mx.concatenate([w_fg, w_mg], axis=0).T)
    packed = (w_dh, w_dm, w_fm_t)
    module.__dict__["_fused_mg_cache"] = (key, packed)
    _MESSAGE_GATE_CACHED_MODULES[id(module)] = module
    return packed


def _can_fuse_message_gate(module):
    if tree_flatten(module.trainable_parameters()):
        return False
    for proj in (module.down_proj, module.forget_gate_proj, module.message_gate_proj):
        if type(proj) is not nn.Linear or getattr(proj, "bias", None) is not None:
            return False
    return True


def _fused_message_gate_call(module, hidden_states, message):
    if (
        not _use_metal()
        or hidden_states.dtype != mx.float32
        or message.dtype != mx.float32
        or hidden_states.size == 0
        or not _can_fuse_message_gate(module)
    ):
        return _ORIG_MESSAGE_GATE_CALL(module, hidden_states, message)
    w_dh, w_dm, w_fm_t = _message_gate_packed_weights(module)
    w_dtype = w_dh.dtype
    uh = layers.unweighted_rms_norm(hidden_states).astype(w_dtype)
    um = layers.unweighted_rms_norm(message).astype(w_dtype)
    states = (uh @ mx.stop_gradient(w_dh) + um @ mx.stop_gradient(w_dm)).astype(mx.float32)
    fm = states @ mx.stop_gradient(w_fm_t)
    return mg_tanh_blend(fm, hidden_states, message)


def attn_gate_mul(attn_out, gate):
    """Fused Metal ``(attn_out.f32 * sigmoid(gate.f32)).astype(gate.dtype)`` with exact VJP."""
    dtype = gate.dtype
    if not _use_metal() or attn_out.size == 0 or attn_out.dtype != dtype:
        return (attn_out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(dtype)
    n = attn_out.size
    n_arr = mx.array([n], dtype=mx.uint32)
    tg = 256
    grid = ((n + tg - 1) // tg * tg, 1, 1)

    @mx.custom_function
    def op(x, g):
        return _attn_gate_fwd_kernel(
            inputs=[x, g, n_arr],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    @op.vjp
    def bwd(inputs, dout, output):
        x, g = inputs
        return _attn_gate_bwd_kernel(
            inputs=[x, g, dout, n_arr],
            template=[("T", dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape, g.shape],
            output_dtypes=[dtype, dtype],
        )

    return op(attn_out, gate)


def fused_softcap_cross_entropy(logits, targets, softcap):
    """Fused Metal logit softcapping + cross-entropy operating directly on raw logits."""
    if not mx.issubdtype(targets.dtype, mx.integer):
        raise ValueError(f"targets must have an integer dtype, got {targets.dtype}")
    if targets.shape != logits.shape[:-1]:
        raise ValueError(
            f"targets shape {targets.shape} must match logits prefix {logits.shape[:-1]}"
        )
    vocab = logits.shape[-1]
    if not _use_metal() or logits.size == 0:
        capped = mx.tanh(logits.astype(mx.float32) / softcap) * softcap
        return nn.losses.cross_entropy(capped, targets).astype(mx.float32)
    rows = logits.size // vocab
    dtype = logits.dtype
    dims = mx.array([vocab], dtype=mx.uint32)
    caps = mx.array([float(softcap), 1.0 / float(softcap)], dtype=mx.float32)
    # Check range before narrowing to int32 so int64 overflows never alias valid indices,
    # while remaining mx.compile-compatible (no eager .item() host sync inside the graph).
    in_range = (targets >= 0) & (targets < vocab)
    tgt_i32 = mx.where(in_range, targets.astype(mx.int32), mx.array(-1, dtype=mx.int32)).reshape(
        rows
    )

    @mx.custom_function
    def op(x):
        loss, lse = _softcap_ce_fwd_kernel(
            inputs=[x, tgt_i32, dims, caps],
            template=[("T", dtype)],
            grid=(rows * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows,), (rows,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return loss, lse

    @op.vjp
    def bwd(x, cotangents, outputs):
        dloss = cotangents[0]
        _, lse = outputs
        return _softcap_ce_bwd_kernel(
            inputs=[x, tgt_i32, lse, dloss, dims, caps],
            template=[("T", dtype)],
            grid=(rows * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    return op(logits)[0].reshape(targets.shape)


def _fused_attend(
    module,
    hidden_states,
    query_states,
    key_states,
    value_states,
    relative_states,
    cache,
    tau=None,
):
    if cache is not None or not _use_metal():
        return _ORIG_ATTEND(
            module,
            hidden_states,
            query_states,
            key_states,
            value_states,
            relative_states,
            cache,
            tau=tau,
        )
    B, L, _ = hidden_states.shape
    gate = module.gate_proj(hidden_states)
    sinks = module.sink_proj(hidden_states)

    query_states = query_states.reshape(B, L, module.num_heads, -1)
    key_states = key_states.reshape(B, L, module.num_key_value_heads, -1)
    value_states = value_states.reshape(B, L, module.num_key_value_heads, -1)
    relative_states = relative_states.reshape(B, L, module.num_heads, -1)
    query_states = module.q_l2_clip(query_states)
    key_states = module.k_l2_clip(key_states)
    value_states = layers.unweighted_rms_norm(
        value_states.astype(mx.float32), module.eps
    ).astype(value_states.dtype)
    relative_states = module.rel_l2_clip(relative_states)
    if tau is not None:
        query_states = (query_states.astype(mx.float32) * tau).astype(query_states.dtype)
        relative_states = (relative_states.astype(mx.float32) * tau).astype(
            relative_states.dtype
        )
    position_bias = module.rel_logits_proj(relative_states)

    query_states = query_states.transpose(0, 2, 1, 3)
    key_states = key_states.transpose(0, 2, 1, 3)
    value_states = value_states.transpose(0, 2, 1, 3)
    attn_output = module._attention(
        query_states, key_states, value_states, position_bias, sinks, None
    )
    attn_output = attn_gate_mul(attn_output.reshape(B, L, -1), gate)
    return module.o_proj(attn_output)


def _fused_experts_call(experts, x, indices):
    x = mx.expand_dims(x, (-2, -3))
    indices = mx.stop_gradient(indices)
    do_sort = indices.size > 0
    idx, inv_order = indices, None
    if do_sort:
        x, idx, inv_order = layers._gather_sort(x, indices)
    gate_up = experts.gate_up_proj(x, idx, sorted_indices=do_sort)
    x = softcapped_swiglu_interleaved(
        gate_up, experts.act_fn.gate_softcap, experts.act_fn.up_softcap
    )
    x = experts.down_proj(x, idx, sorted_indices=do_sort)
    if do_sort:
        x = _scatter_unsort(x, inv_order, indices.shape)
    return x.squeeze(-2)


def _fused_moe_call(module, hidden_states):
    if not _use_metal() or hidden_states.size == 0:
        return _ORIG_MOE_CALL(module, hidden_states)
    group = module.sharding_group
    if group is not None:
        hidden_states = layers.sum_gradients(group)(hidden_states)
    selected_experts, routing_weights = module.gate(hidden_states)
    indices = mx.stop_gradient(selected_experts)
    experts = module.experts
    x_sorted, idx, inv_order, order = gather_ordered_inputs(hidden_states, indices)
    gate_up = experts.gate_up_proj(x_sorted, idx, sorted_indices=True)
    h_mid = softcapped_swiglu_interleaved(
        gate_up, experts.act_fn.gate_softcap, experts.act_fn.up_softcap
    )
    y_sorted = experts.down_proj(h_mid, idx, sorted_indices=True)
    out = scatter_weighted_sum(y_sorted, order, inv_order, routing_weights, hidden_states.shape)
    if group is not None:
        out = mx.distributed.all_sum(out, group=group)
    return out.astype(hidden_states.dtype)


def make_chunked_moe_call(original_call, chunk_size):
    """Chunk token-independent SparseMoeBlock along the sequence axis to bound peak memory."""

    def chunked_call(module, hidden_states):
        length = hidden_states.shape[1]
        if chunk_size <= 0 or length <= chunk_size:
            return original_call(module, hidden_states)
        parts = []
        for lo in range(0, length, chunk_size):
            hi = min(length, lo + chunk_size)
            parts.append(original_call(module, hidden_states[:, lo:hi]))
        return mx.concatenate(parts, axis=1)

    return chunked_call


def cast_lora_bfloat16(model, *, expert_slot_dropout=True):
    """Cast LoRA adapter weights to bfloat16 (opt-in; watch AdamW moment underflow at low LRs)."""
    from mlx_lm.tuner.lora import LoRASwitchLinear

    count = 0
    for _, module in model.named_modules():
        if hasattr(module, "lora_a") and hasattr(module, "lora_b"):
            module.lora_a = module.lora_a.astype(mx.bfloat16)
            module.lora_b = module.lora_b.astype(mx.bfloat16)
            if not expert_slot_dropout and isinstance(module, LoRASwitchLinear):
                module.dropout = lambda x: x
            count += 1
    return count


def install_training_kernels(*, moe_chunk_size=0):
    """Install differentiable fused Metal kernels for Inkling-2-Mini training (idempotent)."""
    clear_message_gate_cache()
    layers._depth_attention = depth_attention
    layers.Experts.__call__ = _fused_experts_call
    layers.TopKRouter.__call__ = fast_training_router
    layers.ShortConvolution.__call__ = _fused_short_conv_call
    layers.DynamicShortConvolution.__call__ = _fused_dyn_short_conv_call
    layers.L2Clip.__call__ = _fused_l2_clip_call
    layers.ScaledL2Clip.__call__ = _fused_scaled_l2_clip_call
    layers.MessageGate.__call__ = _fused_message_gate_call
    layers.Attention._attend = _fused_attend
    if moe_chunk_size and moe_chunk_size > 0:
        layers.SparseMoeBlock.__call__ = make_chunked_moe_call(_fused_moe_call, moe_chunk_size)
    else:
        layers.SparseMoeBlock.__call__ = _fused_moe_call


def restore_training_kernels():
    """Restore the original mlx_lm Inkling layer methods and release packed weight caches."""
    clear_message_gate_cache()
    layers._depth_attention = _ORIG_DEPTH_ATTENTION
    layers.Experts.__call__ = _ORIG_EXPERTS_CALL
    layers.TopKRouter.__call__ = _ORIG_ROUTER_CALL
    layers.SparseMoeBlock.__call__ = _ORIG_MOE_CALL
    layers.ShortConvolution.__call__ = _ORIG_SHORT_CONV_CALL
    layers.DynamicShortConvolution.__call__ = _ORIG_DYN_SHORT_CONV_CALL
    layers.L2Clip.__call__ = _ORIG_L2_CLIP_CALL
    layers.ScaledL2Clip.__call__ = _ORIG_SCALED_L2_CLIP_CALL
    layers.MessageGate.__call__ = _ORIG_MESSAGE_GATE_CALL
    layers.Attention._attend = _ORIG_ATTEND
