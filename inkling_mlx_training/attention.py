# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""Fused Metal FlashAttention-2 forward and backward for Inkling relative attention on MLX."""

import mlx.core as mx
from mlx_lm.models.inkling2 import layers

REFERENCE = layers._attention_reference
BLOCK = 128

_LN2 = 0.6931471805599453
_BQ = 32
_BK = 32
_TG = 128

_FWD_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK_TILE = 16;
    constexpr int LD = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    threadgroup M Ks[BK_TILE * LD];
    threadgroup M Vs[BK_TILE * LD];

    simdgroup_matrix<M, 8, 8> q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        M q0v = M(0.0f), q1v = M(0.0f);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            q0v = M(float(qp[0]));
            q1v = M(float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = q0v;
        q_frag[db].thread_elements()[1] = q1v;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Online softmax initialized with the zero-value sink logit.
    float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    const int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK_TILE * BK_TILE; k0 <= last_diag; k0 += BK_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK_TILE * D / 4; c += TG) {
            const int r = c / (D / 4);
            const int col = (c % (D / 4)) * 4;
            const int key = k0 + r;
            vec<T, 4> kv = vec<T, 4>(0);
            vec<T, 4> vv = vec<T, 4>(0);
            if (key < S) {
                kv = *(const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                vv = *(const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
            }
            for (int j = 0; j < 4; ++j) {
                Ks[r * LD + col + j] = M(float(kv[j]));
                Vs[r * LD + col + j] = M(float(vv[j]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_matrix<M, 8, 8> k_frag;
                simdgroup_load(k_frag, Ks + kb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        const bool tile_has_rel = first_diag - (k0 + BK_TILE - 1) < R;
        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && key < S && (WINDOW == 0 || d < WINDOW);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (tile_has_rel && d < R) {
                        s += float(bias[d]) * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = metal::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_matrix<M, 8, 8> probs[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = metal::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = M(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK_TILE / 8; ++kb) {
                simdgroup_matrix<M, 8, 8> v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LD + db * 8, LD);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
        const float inv_sum = 1.0f / row_sum;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(acc[db].thread_elements()[0] * inv_sum);
            op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] * inv_sum);
        }
        if (fn == 0) {
            lse[(size_t(batch) * HQ + head) * L + row] = row_max + metal::log2(row_sum);
        }
    }
"""

_BWD_DQ_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK_TILE = 16;
    constexpr int LD = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    threadgroup M Ks[BK_TILE * LD];
    threadgroup M Vs[BK_TILE * LD];

    simdgroup_matrix<M, 8, 8> q_frag[D / 8];
    simdgroup_matrix<M, 8, 8> do_frag[D / 8];
    simdgroup_float8x8 dq_acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        M q0v = M(0.0f), q1v = M(0.0f), do0 = M(0.0f), do1 = M(0.0f);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            const device T* dop = dout + (size_t(batch * L + row) * HQ + head) * D + db * 8 + fn;
            q0v = M(float(qp[0]));
            q1v = M(float(qp[1]));
            do0 = M(float(dop[0]));
            do1 = M(float(dop[1]));
        }
        q_frag[db].thread_elements()[0] = q0v;
        q_frag[db].thread_elements()[1] = q1v;
        do_frag[db].thread_elements()[0] = do0;
        do_frag[db].thread_elements()[1] = do1;
        dq_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float row_lse = row_ok ? lse[(size_t(batch) * HQ + head) * L + row] : 0.0f;
    const float row_delta = row_ok ? delta[(size_t(batch) * HQ + head) * L + row] : 0.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;
    device T* dbias = drel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    const int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK_TILE * BK_TILE; k0 <= last_diag; k0 += BK_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK_TILE * D / 4; c += TG) {
            const int r = c / (D / 4);
            const int col = (c % (D / 4)) * 4;
            const int key = k0 + r;
            vec<T, 4> kv = vec<T, 4>(0);
            vec<T, 4> vv = vec<T, 4>(0);
            if (key < S) {
                kv = *(const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                vv = *(const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
            }
            for (int j = 0; j < 4; ++j) {
                Ks[r * LD + col + j] = M(float(kv[j]));
                Vs[r * LD + col + j] = M(float(vv[j]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK_TILE / 8];
        simdgroup_float8x8 dp[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_matrix<M, 8, 8> k_frag, v_frag;
                simdgroup_load(k_frag, Ks + kb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_load(v_frag, Vs + kb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
                simdgroup_multiply_accumulate(dp[kb], do_frag[db], v_frag, dp[kb]);
            }
        }

        const bool tile_has_rel = first_diag - (k0 + BK_TILE - 1) < R;
        simdgroup_matrix<M, 8, 8> ds_frag[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && key < S && (WINDOW == 0 || d < WINDOW);
                float ds = 0.0f;
                if (visible) {
                    float s = scores[kb].thread_elements()[e] * qscale;
                    if (tile_has_rel && d < R) {
                        s += float(bias[d]) * LOG2E;
                    }
                    const float p = metal::exp2(s - row_lse);
                    ds = p * (dp[kb].thread_elements()[e] - row_delta);
                    if (tile_has_rel && d < R) {
                        dbias[d] = T(ds);
                    }
                }
                ds_frag[kb].thread_elements()[e] = M(ds);
            }
        }

        for (int db = 0; db < D / 8; ++db) {
            for (int kb = 0; kb < BK_TILE / 8; ++kb) {
                simdgroup_matrix<M, 8, 8> k_frag_nt;
                simdgroup_load(k_frag_nt, Ks + kb * 8 * LD + db * 8, LD);
                simdgroup_multiply_accumulate(dq_acc[db], ds_frag[kb], k_frag_nt, dq_acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* dqp = dq + (size_t(batch * HQ + head) * L + row) * D;
        for (int db = 0; db < D / 8; ++db) {
            dqp[db * 8 + fn] = T(dq_acc[db].thread_elements()[0] * scale);
            dqp[db * 8 + fn + 1] = T(dq_acc[db].thread_elements()[1] * scale);
        }
        int valid_end = max(0, min(R, diag + 1));
        if (WINDOW > 0) {
            valid_end = min(valid_end, WINDOW);
        }
        for (int d = valid_end + (fn / 2); d < R; d += 4) {
            dbias[d] = T(0.0f);
        }
    }
"""

_BWD_DKDV_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int LD = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int k0 = threadgroup_position_in_grid.x * BK;
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int key = k0 + int(sg) * 8 + fm;
    const bool key_ok = key < S;

    // Keep K/V tiles in threadgroup memory to avoid register spilling in dk_acc/dv_acc.
    threadgroup M Ks[BK * LD];
    threadgroup M Vs[BK * LD];
    threadgroup M Qs[BQ_TILE * LD];
    threadgroup M dOs[BQ_TILE * LD];
    threadgroup float lse_s[BQ_TILE];
    threadgroup float delta_s[BQ_TILE];

    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];
    for (int c = tid; c < BK * D / 4; c += TG) {
        const int r = c / (D / 4);
        const int col = (c % (D / 4)) * 4;
        const int kr = k0 + r;
        vec<T, 4> kv = vec<T, 4>(0);
        vec<T, 4> vv = vec<T, 4>(0);
        if (kr < S) {
            kv = *(const device vec<T, 4>*)(k_head + kr * k_strides[2] + col);
            vv = *(const device vec<T, 4>*)(v_head + kr * v_strides[2] + col);
        }
        for (int j = 0; j < 4; ++j) {
            Ks[r * LD + col + j] = M(float(kv[j]));
            Vs[r * LD + col + j] = M(float(vv[j]));
        }
    }

    simdgroup_float8x8 dk_acc[D / 8];
    simdgroup_float8x8 dv_acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        dk_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int shift = S - L;
    const int first_q = max(0, k0 - shift);
    const int last_q = WINDOW > 0 ? min(L - 1, k0 + BK - 1 + WINDOW - 1 - shift) : (L - 1);
    const device T* q_head = q + batch * q_strides[0] + head * q_strides[1];
    const device float* lse_head = lse + (size_t(batch) * HQ + head) * L;
    const device float* delta_head = delta + (size_t(batch) * HQ + head) * L;
    const int k_base = int(sg) * 8;

    for (int q0 = first_q / BQ_TILE * BQ_TILE; q0 <= last_q; q0 += BQ_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BQ_TILE * D / 4; c += TG) {
            const int r = c / (D / 4);
            const int col = (c % (D / 4)) * 4;
            const int qrow = q0 + r;
            vec<T, 4> qv = vec<T, 4>(0);
            vec<T, 4> dov = vec<T, 4>(0);
            if (qrow < L) {
                qv = *(const device vec<T, 4>*)(q_head + qrow * q_strides[2] + col);
                dov = *(const device vec<T, 4>*)(
                    dout + (size_t(batch * L + qrow) * HQ + head) * D + col
                );
            }
            for (int j = 0; j < 4; ++j) {
                Qs[r * LD + col + j] = M(float(qv[j]));
                dOs[r * LD + col + j] = M(float(dov[j]));
            }
        }
        if (tid < BQ_TILE) {
            const int qrow = q0 + int(tid);
            lse_s[tid] = qrow < L ? lse_head[qrow] : 0.0f;
            delta_s[tid] = qrow < L ? delta_head[qrow] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + k_base >= S) {
            continue;
        }

        simdgroup_float8x8 scores_t[BQ_TILE / 8];
        simdgroup_float8x8 dp_t[BQ_TILE / 8];
        for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
            scores_t[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp_t[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_matrix<M, 8, 8> kf, vf, qf, dof;
                simdgroup_load(kf, Ks + k_base * LD + db * 8, LD);
                simdgroup_load(qf, Qs + qb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(scores_t[qb], kf, qf, scores_t[qb]);
                simdgroup_load(vf, Vs + k_base * LD + db * 8, LD);
                simdgroup_load(dof, dOs + qb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(dp_t[qb], vf, dof, dp_t[qb]);
            }
        }

        const bool tile_has_rel = (shift + q0) - (k0 + BK - 1) < R;
        simdgroup_matrix<M, 8, 8> p_t[BQ_TILE / 8];
        simdgroup_matrix<M, 8, 8> ds_t[BQ_TILE / 8];
        for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
            for (int e = 0; e < 2; ++e) {
                const int qlocal = qb * 8 + fn + e;
                const int qrow = q0 + qlocal;
                const int diag = shift + qrow;
                const int d = diag - key;
                const bool visible = key_ok && qrow < L && d >= 0 && (WINDOW == 0 || d < WINDOW);
                float pv = 0.0f;
                float dsv = 0.0f;
                if (visible) {
                    float s = scores_t[qb].thread_elements()[e] * qscale;
                    if (tile_has_rel && d < R) {
                        s += float(rel[(size_t(batch * L + qrow) * HQ + head) * R + d]) * LOG2E;
                    }
                    pv = metal::exp2(s - lse_s[qlocal]);
                    dsv = pv * (dp_t[qb].thread_elements()[e] - delta_s[qlocal]);
                }
                p_t[qb].thread_elements()[e] = M(pv);
                ds_t[qb].thread_elements()[e] = M(dsv);
            }
        }

        for (int db = 0; db < D / 8; ++db) {
            for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
                simdgroup_matrix<M, 8, 8> qf, dof;
                simdgroup_load(qf, Qs + qb * 8 * LD + db * 8, LD);
                simdgroup_load(dof, dOs + qb * 8 * LD + db * 8, LD);
                simdgroup_multiply_accumulate(dk_acc[db], ds_t[qb], qf, dk_acc[db]);
                simdgroup_multiply_accumulate(dv_acc[db], p_t[qb], dof, dv_acc[db]);
            }
        }
    }

    if (key_ok) {
        device float* dkp = dk + (size_t(batch * HQ + head) * S + key) * D;
        device float* dvp = dv + (size_t(batch * HQ + head) * S + key) * D;
        for (int db = 0; db < D / 8; ++db) {
            dkp[db * 8 + fn] = dk_acc[db].thread_elements()[0] * scale;
            dkp[db * 8 + fn + 1] = dk_acc[db].thread_elements()[1] * scale;
            dvp[db * 8 + fn] = dv_acc[db].thread_elements()[0];
            dvp[db * 8 + fn + 1] = dv_acc[db].thread_elements()[1];
        }
    }
"""

_BWD_DQ_TGMEM_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK_TILE = 16;
    constexpr int LD = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int num_q_blocks = (L + BQ - 1) / BQ;
    const int q0 = (num_q_blocks - 1 - int(threadgroup_position_in_grid.x)) * BQ;
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int q_base = int(sg) * 8;
    const int row = q0 + q_base + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    threadgroup M Qs[BQ * LD];
    threadgroup M dOs[BQ * LD];
    threadgroup M Ks[BK_TILE * LD];
    threadgroup M Vs[BK_TILE * LD];

    const device T* q_head = q + batch * q_strides[0] + head * q_strides[1];
    for (int c = tid; c < BQ * D / 4; c += TG) {
        const int r = c / (D / 4);
        const int col = (c % (D / 4)) * 4;
        const int qrow = q0 + r;
        vec<T, 4> qv = vec<T, 4>(0);
        vec<T, 4> dov = vec<T, 4>(0);
        if (qrow < L) {
            qv = *(const device vec<T, 4>*)(q_head + qrow * q_strides[2] + col);
            dov = *(const device vec<T, 4>*)(
                dout + (size_t(batch * L + qrow) * HQ + head) * D + col
            );
        }
        *(threadgroup vec<M, 4>*)(Qs + r * LD + col) = vec<M, 4>(qv);
        *(threadgroup vec<M, 4>*)(dOs + r * LD + col) = vec<M, 4>(dov);
    }

    simdgroup_float8x8 dq_acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        dq_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float row_lse = row_ok ? lse[(size_t(batch) * HQ + head) * L + row] : 0.0f;
    const float row_delta = row_ok ? delta[(size_t(batch) * HQ + head) * L + row] : 0.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;
    device T* dbias = drel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    const int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK_TILE * BK_TILE; k0 <= last_diag; k0 += BK_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK_TILE * D / 4; c += TG) {
            const int r = c / (D / 4);
            const int col = (c % (D / 4)) * 4;
            const int key = k0 + r;
            vec<T, 4> kv = vec<T, 4>(0);
            vec<T, 4> vv = vec<T, 4>(0);
            if (key < S) {
                kv = *(const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                vv = *(const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
            }
            *(threadgroup vec<M, 4>*)(Ks + r * LD + col) = vec<M, 4>(kv);
            *(threadgroup vec<M, 4>*)(Vs + r * LD + col) = vec<M, 4>(vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + q_base >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK_TILE / 8];
        simdgroup_float8x8 dp[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_matrix<M, 8, 8> qf, dof, kf, vf;
                simdgroup_load(qf, Qs + q_base * LD + db * 8, LD);
                simdgroup_load(kf, Ks + kb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[kb], qf, kf, scores[kb]);
                simdgroup_load(dof, dOs + q_base * LD + db * 8, LD);
                simdgroup_load(vf, Vs + kb * 8 * LD + db * 8, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(dp[kb], dof, vf, dp[kb]);
            }
        }

        const bool tile_has_rel = first_diag - (k0 + BK_TILE - 1) < R;
        simdgroup_matrix<M, 8, 8> ds_frag[BK_TILE / 8];
        for (int kb = 0; kb < BK_TILE / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && key < S && (WINDOW == 0 || d < WINDOW);
                float ds = 0.0f;
                if (visible) {
                    float s = scores[kb].thread_elements()[e] * qscale;
                    if (tile_has_rel && d < R) {
                        s += float(bias[d]) * LOG2E;
                    }
                    const float p = metal::fast::exp2(s - row_lse);
                    ds = p * (dp[kb].thread_elements()[e] - row_delta);
                    if (tile_has_rel && d < R) {
                        dbias[d] = T(ds);
                    }
                }
                ds_frag[kb].thread_elements()[e] = M(ds);
            }
        }

        for (int db = 0; db < D / 8; ++db) {
            for (int kb = 0; kb < BK_TILE / 8; ++kb) {
                simdgroup_matrix<M, 8, 8> k_frag_nt;
                simdgroup_load(k_frag_nt, Ks + kb * 8 * LD + db * 8, LD);
                simdgroup_multiply_accumulate(dq_acc[db], ds_frag[kb], k_frag_nt, dq_acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* dqp = dq + (size_t(batch * HQ + head) * L + row) * D;
        for (int db = 0; db < D / 8; ++db) {
            dqp[db * 8 + fn] = T(dq_acc[db].thread_elements()[0] * scale);
            dqp[db * 8 + fn + 1] = T(dq_acc[db].thread_elements()[1] * scale);
        }
        int valid_end = max(0, min(R, diag + 1));
        if (WINDOW > 0) {
            valid_end = min(valid_end, WINDOW);
        }
        for (int d = valid_end + (fn / 2); d < R; d += 4) {
            dbias[d] = T(0.0f);
        }
    }
"""

_BWD_DKDV_SPLITSG_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int LD = D + 8;
    constexpr int LDS = BQ_TILE + 4;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int num_k_blocks = (S + BK - 1) / BK;
    const int k0 = (num_k_blocks - 1 - int(threadgroup_position_in_grid.x)) * BK;
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int k_sg = int(sg) >> 1;
    const int role = int(sg) & 1;
    const int k_base = k_sg * 8;
    const int key = k0 + k_base + fm;
    const bool key_ok = key < S;

    threadgroup M Ks[BK * LD];
    threadgroup M Vs[BK * LD];
    threadgroup M Qs[BQ_TILE * LD];
    threadgroup M dOs[BQ_TILE * LD];
    threadgroup float Ss[BK * LDS];
    threadgroup float dPs[BK * LDS];
    threadgroup float lse_s[BQ_TILE];
    threadgroup float delta_s[BQ_TILE];

    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];
    for (int c = tid; c < BK * D / 4; c += TG) {
        const int r = c / (D / 4);
        const int col = (c % (D / 4)) * 4;
        const int kr = k0 + r;
        vec<T, 4> kv = vec<T, 4>(0);
        vec<T, 4> vv = vec<T, 4>(0);
        if (kr < S) {
            kv = *(const device vec<T, 4>*)(k_head + kr * k_strides[2] + col);
            vv = *(const device vec<T, 4>*)(v_head + kr * v_strides[2] + col);
        }
        *(threadgroup vec<M, 4>*)(Ks + r * LD + col) = vec<M, 4>(kv);
        *(threadgroup vec<M, 4>*)(Vs + r * LD + col) = vec<M, 4>(vv);
    }

    // Role 0 accumulates dK; role 1 accumulates dV (16 accumulators per simdgroup vs 32).
    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int shift = S - L;
    const int first_q = max(0, k0 - shift);
    const int last_q = WINDOW > 0 ? min(L - 1, k0 + BK - 1 + WINDOW - 1 - shift) : (L - 1);
    const device T* q_head = q + batch * q_strides[0] + head * q_strides[1];
    const device float* lse_head = lse + (size_t(batch) * HQ + head) * L;
    const device float* delta_head = delta + (size_t(batch) * HQ + head) * L;

    for (int q0 = first_q / BQ_TILE * BQ_TILE; q0 <= last_q; q0 += BQ_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BQ_TILE * D / 4; c += TG) {
            const int r = c / (D / 4);
            const int col = (c % (D / 4)) * 4;
            const int qrow = q0 + r;
            vec<T, 4> qv = vec<T, 4>(0);
            vec<T, 4> dov = vec<T, 4>(0);
            if (qrow < L) {
                qv = *(const device vec<T, 4>*)(q_head + qrow * q_strides[2] + col);
                dov = *(const device vec<T, 4>*)(
                    dout + (size_t(batch * L + qrow) * HQ + head) * D + col
                );
            }
            *(threadgroup vec<M, 4>*)(Qs + r * LD + col) = vec<M, 4>(qv);
            *(threadgroup vec<M, 4>*)(dOs + r * LD + col) = vec<M, 4>(dov);
        }
        if (tid < BQ_TILE) {
            const int qrow = q0 + int(tid);
            lse_s[tid] = qrow < L ? lse_head[qrow] : 0.0f;
            delta_s[tid] = qrow < L ? delta_head[qrow] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + k_base < S) {
            for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
                simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (role == 0) {
                    for (int db = 0; db < D / 8; ++db) {
                        simdgroup_matrix<M, 8, 8> kf, qf;
                        simdgroup_load(kf, Ks + k_base * LD + db * 8, LD);
                        simdgroup_load(qf, Qs + qb * 8 * LD + db * 8, LD, ulong2(0), true);
                        simdgroup_multiply_accumulate(m, kf, qf, m);
                    }
                    simdgroup_store(m, Ss + k_base * LDS + qb * 8, LDS);
                } else {
                    for (int db = 0; db < D / 8; ++db) {
                        simdgroup_matrix<M, 8, 8> vf, dof;
                        simdgroup_load(vf, Vs + k_base * LD + db * 8, LD);
                        simdgroup_load(dof, dOs + qb * 8 * LD + db * 8, LD, ulong2(0), true);
                        simdgroup_multiply_accumulate(m, vf, dof, m);
                    }
                    simdgroup_store(m, dPs + k_base * LDS + qb * 8, LDS);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + k_base < S) {
            const bool tile_has_rel = (shift + q0) - (k0 + BK - 1) < R;
            simdgroup_matrix<M, 8, 8> w_t[BQ_TILE / 8];
            for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
                for (int e = 0; e < 2; ++e) {
                    const int qlocal = qb * 8 + fn + e;
                    const int qrow = q0 + qlocal;
                    const int diag = shift + qrow;
                    const int d = diag - key;
                    const bool visible = key_ok && qrow < L && d >= 0 && (WINDOW == 0 || d < WINDOW);
                    float wv = 0.0f;
                    if (visible) {
                        float s = Ss[(k_base + fm) * LDS + qlocal] * qscale;
                        if (tile_has_rel && d < R) {
                            s += float(rel[(size_t(batch * L + qrow) * HQ + head) * R + d]) * LOG2E;
                        }
                        const float pv = metal::fast::exp2(s - lse_s[qlocal]);
                        wv = (role == 0)
                            ? (pv * (dPs[(k_base + fm) * LDS + qlocal] - delta_s[qlocal]))
                            : pv;
                    }
                    w_t[qb].thread_elements()[e] = M(wv);
                }
            }

            if (role == 0) {
                for (int db = 0; db < D / 8; ++db) {
                    for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
                        simdgroup_matrix<M, 8, 8> qf;
                        simdgroup_load(qf, Qs + qb * 8 * LD + db * 8, LD);
                        simdgroup_multiply_accumulate(acc[db], w_t[qb], qf, acc[db]);
                    }
                }
            } else {
                for (int db = 0; db < D / 8; ++db) {
                    for (int qb = 0; qb < BQ_TILE / 8; ++qb) {
                        simdgroup_matrix<M, 8, 8> dof;
                        simdgroup_load(dof, dOs + qb * 8 * LD + db * 8, LD);
                        simdgroup_multiply_accumulate(acc[db], w_t[qb], dof, acc[db]);
                    }
                }
            }
        }
    }

    if (key_ok) {
        if (role == 0) {
            device float* dkp = dk + (size_t(batch * HQ + head) * S + key) * D;
            for (int db = 0; db < D / 8; ++db) {
                dkp[db * 8 + fn] = acc[db].thread_elements()[0] * scale;
                dkp[db * 8 + fn + 1] = acc[db].thread_elements()[1] * scale;
            }
        } else {
            device float* dvp = dv + (size_t(batch * HQ + head) * S + key) * D;
            for (int db = 0; db < D / 8; ++db) {
                dvp[db * 8 + fn] = acc[db].thread_elements()[0];
                dvp[db * 8 + fn + 1] = acc[db].thread_elements()[1];
            }
        }
    }
"""

_fwd_kernel = mx.fast.metal_kernel(
    name="inkling_rel_attn_fwd",
    input_names=["q", "k", "v", "rel", "sinks", "sizes", "scale"],
    output_names=["out", "lse"],
    source=_FWD_SOURCE,
    ensure_row_contiguous=False,
)

_bwd_dq_kernel = mx.fast.metal_kernel(
    name="inkling_rel_attn_bwd_dq",
    input_names=["q", "k", "v", "rel", "dout", "lse", "delta", "sizes", "scale"],
    output_names=["dq", "drel"],
    source=_BWD_DQ_SOURCE,
    ensure_row_contiguous=False,
)

_bwd_dq_tgmem_kernel = mx.fast.metal_kernel(
    name="inkling_rel_attn_bwd_dq_tgmem",
    input_names=["q", "k", "v", "rel", "dout", "lse", "delta", "sizes", "scale"],
    output_names=["dq", "drel"],
    source=_BWD_DQ_TGMEM_SOURCE,
    ensure_row_contiguous=False,
)

_bwd_dkdv_kernel = mx.fast.metal_kernel(
    name="inkling_rel_attn_bwd_dkdv",
    input_names=["q", "k", "v", "rel", "dout", "lse", "delta", "sizes", "scale"],
    output_names=["dk", "dv"],
    source=_BWD_DKDV_SOURCE,
    ensure_row_contiguous=False,
)

_bwd_dkdv_splitsg_kernel = mx.fast.metal_kernel(
    name="inkling_rel_attn_bwd_dkdv_splitsg",
    input_names=["q", "k", "v", "rel", "dout", "lse", "delta", "sizes", "scale"],
    output_names=["dk", "dv"],
    source=_BWD_DKDV_SPLITSG_SOURCE,
    ensure_row_contiguous=False,
)


def _can_use_metal(query, key, query_positions, key_positions):
    """Return True when inputs satisfy the Metal FlashAttention-2 shader contract.

    Assumes standard contiguous causal positions (``0..L-1``) when 1-D position arrays
    are passed, matching Inkling-2-Mini's uncached training forward pass.
    """
    width = query.shape[-1]
    return (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and 0 < width <= 128
        and width % 8 == 0
        and query.shape[2] > 0
        and key.shape[2] == query.shape[2]
        and key.shape[1] > 0
        and query.shape[1] % key.shape[1] == 0
        and query_positions.ndim == 1
        and key_positions.ndim == 1
    )


def flash_relative_attention(
    query,
    key,
    value,
    position_bias,
    sinks,
    *,
    scale,
    window,
):
    """Differentiable Metal FlashAttention-2 with learned relative bias and per-token sinks.

    Assumes contiguous causal positions where query row ``i`` attends to key indices
    ``<= (S - L + i)`` with ``S >= L``.
    """
    batch, heads, length, width = query.shape
    kv_heads, key_len = key.shape[1], key.shape[2]
    if width <= 0 or width > 128 or width % 8 != 0:
        raise ValueError(f"Expected head dim in (0, 128] divisible by 8, got {width}")
    if kv_heads <= 0 or heads % kv_heads != 0:
        raise ValueError(f"Expected query heads ({heads}) divisible by kv_heads ({kv_heads})")
    if length <= 0 or key_len < length:
        raise ValueError(f"Expected key_len ({key_len}) >= query length ({length}) > 0")
    if window < 0:
        raise ValueError(f"Expected non-negative window, got {window}")

    rel_extent = position_bias.shape[-1]
    groups = heads // kv_heads

    io_dtype = query.dtype
    # Match Apple's inference kernel (FP16 MMA) in forward for higher mantissa precision;
    # keep BF16 MMA in backward so small gradients never underflow FP16's exponent range.
    fwd_mma_dtype = mx.float16 if io_dtype == mx.bfloat16 else mx.float32
    bwd_mma_dtype = mx.bfloat16 if io_dtype == mx.bfloat16 else mx.float32
    sizes = mx.array([length, key_len], dtype=mx.int32)
    scale_arr = mx.array(scale, dtype=mx.float32)

    # Stay within Metal's 32 KiB threadgroup memory limit when M is float32 and D > 64.
    use_fast_bwd = io_dtype == mx.bfloat16 and bwd_mma_dtype == mx.bfloat16 and width <= 128
    if use_fast_bwd:
        bk, k_tg, bq_tile = 16, _TG, 16
        dq_kernel = _bwd_dq_tgmem_kernel
        dk_kernel = _bwd_dkdv_splitsg_kernel
    elif bwd_mma_dtype == mx.float32 and width > 64:
        bk, k_tg, bq_tile = 16, 64, 8
        dq_kernel = _bwd_dq_kernel
        dk_kernel = _bwd_dkdv_kernel
    else:
        bk, k_tg, bq_tile = _BK, _TG, 16
        dq_kernel = _bwd_dq_kernel
        dk_kernel = _bwd_dkdv_kernel

    fwd_tmpl = [
        ("T", io_dtype),
        ("M", fwd_mma_dtype),
        ("D", width),
        ("HQ", heads),
        ("HKV", kv_heads),
        ("R", rel_extent),
        ("WINDOW", window),
        ("BQ", _BQ),
        ("TG", _TG),
    ]
    dq_tmpl = [
        ("T", io_dtype),
        ("M", bwd_mma_dtype),
        ("D", width),
        ("HQ", heads),
        ("HKV", kv_heads),
        ("R", rel_extent),
        ("WINDOW", window),
        ("BQ", _BQ),
        ("TG", _TG),
    ]
    dk_tmpl = [
        ("T", io_dtype),
        ("M", bwd_mma_dtype),
        ("D", width),
        ("HQ", heads),
        ("HKV", kv_heads),
        ("R", rel_extent),
        ("WINDOW", window),
        ("BK", bk),
        ("BQ_TILE", bq_tile),
        ("TG", k_tg),
    ]
    q_grid = ((length + _BQ - 1) // _BQ * _TG, heads, batch)
    k_grid = ((key_len + bk - 1) // bk * k_tg, heads, batch)

    @mx.custom_function
    def attend(q, k, v, rel, s):
        k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
        v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
        rel_in = mx.contiguous(rel if rel.dtype == io_dtype else rel.astype(io_dtype))
        s_in = mx.contiguous(s.astype(mx.float32))
        out, lse = _fwd_kernel(
            inputs=[q, k_in, v_in, rel_in, s_in, sizes, scale_arr],
            template=fwd_tmpl,
            grid=q_grid,
            threadgroup=(_TG, 1, 1),
            output_shapes=[(batch, length, heads, width), (batch, heads, length)],
            output_dtypes=[io_dtype, mx.float32],
        )
        return (out if out.dtype == value.dtype else out.astype(value.dtype)), lse

    @attend.vjp
    def backward(inputs, cotangents, outputs):
        q, k, v, rel, s = inputs
        dy = cotangents[0]
        out, lse = outputs

        k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
        v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
        rel_c = mx.contiguous(rel if rel.dtype == io_dtype else rel.astype(io_dtype))
        dy_c = mx.contiguous(dy if dy.dtype == io_dtype else dy.astype(io_dtype))

        delta = mx.sum(dy_c.astype(mx.float32) * out.astype(mx.float32), axis=-1)
        delta = mx.contiguous(delta.transpose(0, 2, 1))
        p_sink = mx.exp(s.astype(mx.float32).transpose(0, 2, 1) - lse * _LN2)
        dsinks = (-p_sink * delta).transpose(0, 2, 1).astype(s.dtype)

        dq, drel = dq_kernel(
            inputs=[q, k_in, v_in, rel_c, dy_c, lse, delta, sizes, scale_arr],
            template=dq_tmpl,
            grid=q_grid,
            threadgroup=(_TG, 1, 1),
            output_shapes=[(batch, heads, length, width), (batch, length, heads, rel_extent)],
            output_dtypes=[io_dtype, io_dtype],
        )
        dk_h, dv_h = dk_kernel(
            inputs=[q, k_in, v_in, rel_c, dy_c, lse, delta, sizes, scale_arr],
            template=dk_tmpl,
            grid=k_grid,
            threadgroup=(k_tg, 1, 1),
            output_shapes=[(batch, heads, key_len, width), (batch, heads, key_len, width)],
            output_dtypes=[mx.float32, mx.float32],
        )
        dk = dk_h.reshape(batch, kv_heads, groups, key_len, width).sum(axis=2).astype(k.dtype)
        dv = dv_h.reshape(batch, kv_heads, groups, key_len, width).sum(axis=2).astype(v.dtype)
        if drel.dtype != rel.dtype:
            drel = drel.astype(rel.dtype)
        return dq, dk, dv, drel, dsinks

    return attend(query, key, value, position_bias, sinks)[0]


def bounded(
    query,
    key,
    value,
    position_bias,
    sinks,
    *,
    scale,
    window,
    query_positions,
    key_positions,
    block_size=BLOCK,
    output_gradient=None,
    key_slab_size=None,
):
    """Drop-in differentiable Inkling attention using fused Metal FlashAttention-2."""
    del block_size, key_slab_size
    if not _can_use_metal(query, key, query_positions, key_positions):
        if output_gradient is not None:
            _, grads = mx.vjp(
                lambda *a: REFERENCE(
                    *a,
                    scale=scale,
                    window=window,
                    query_positions=query_positions,
                    key_positions=key_positions,
                ),
                [query, key, value, position_bias, sinks],
                [output_gradient],
            )
            return tuple(grads)
        return REFERENCE(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=scale,
            window=window,
            query_positions=query_positions,
            key_positions=key_positions,
        )

    if output_gradient is not None:
        _, grads = mx.vjp(
            lambda *a: flash_relative_attention(*a, scale=scale, window=window),
            [query, key, value, position_bias, sinks],
            [output_gradient],
        )
        return tuple(grads)
    return flash_relative_attention(
        query, key, value, position_bias, sinks, scale=scale, window=window
    )


def check_operator():
    """Compare all five differentiable inputs across block and sliding-window boundaries."""
    observations = []
    for window in (0, 7, 24):
        b, h, g, n, d = 1, 4, 2, 35, 8
        arrays = [
            mx.random.normal(s)
            for s in ((b, h, n, d), (b, g, n, d), (b, g, n, d), (b, n, h, 11), (b, n, h))
        ]
        pos = mx.arange(n)
        opts = dict(scale=d**-0.5, window=window, query_positions=pos, key_positions=pos)
        expected = REFERENCE(*arrays, **opts)
        delta = mx.random.normal(expected.shape)
        _, base = mx.vjp(lambda *a: REFERENCE(*a, **opts), arrays, [delta])
        actual, grads = mx.vjp(
            lambda *a: bounded(*a, **opts, block_size=8, key_slab_size=16), arrays, [delta]
        )
        val = actual[0] if isinstance(actual, (tuple, list)) else actual
        error = max(mx.max(mx.abs(a - b)).item() for a, b in zip(base, grads, strict=True))
        out_error = mx.max(mx.abs(expected - val)).item()
        if not max(error, out_error) < 1e-4:
            raise ValueError(
                f"Attention output/gradient mismatch at window {window}: {out_error}, {error}"
            )
        observations.append(dict(window=window, output_max_abs=out_error, gradient_max_abs=error))
    return observations
