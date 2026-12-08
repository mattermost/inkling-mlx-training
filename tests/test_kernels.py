# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""Standalone unit tests for Inkling-2-Mini differentiable Metal kernels and checkpointing."""

import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.layers.moe import SwitchLinear, _gather_sort, _scatter_unsort
from mlx_lm.models.inkling2 import layers
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

from inkling_mlx_training import attention, checkpointing, kernels, patches


def _reference_router(router, hidden_states):
    scores = mx.sigmoid(hidden_states.astype(mx.float32) @ router.weight.T)
    biased = scores + router.e_score_correction_bias
    indices = mx.stop_gradient(mx.argpartition(-biased, kth=router.top_k - 1)[..., : router.top_k])
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + layers._ROUTER_SCORE_EPS)
    return indices, weights * router.routed_scaling_factor


class _MockLoopLayer(nn.Module):
    def __init__(self, dims, *, is_block_boundary=False):
        super().__init__()
        self.is_block_boundary = is_block_boundary
        self.proj = nn.Linear(dims, dims, bias=False)

    def __call__(self, h, block_states, cache=None, conv_mask=None, messages=None):
        del cache, conv_mask
        x = h
        if messages is not None:
            x = x + messages.astype(h.dtype) * 0.1
        h_new = x + self.proj(x) * 0.1
        if self.is_block_boundary:
            new_slice = h_new.astype(mx.float32)[None, ...]
            b_new = (
                new_slice
                if block_states is None
                else mx.concatenate([block_states, new_slice], axis=0)
            )
            return h_new, b_new
        return h_new, block_states


class _MockLoopedLanguageModel(nn.Module):
    def __init__(self, vocab=32, dims=16):
        super().__init__()
        self.pipeline_size = 1
        self.embed_tokens = nn.Embedding(vocab, dims)
        # 8 physical layers: prelude [0, 2), looped core [2, 6) with 2 block boundaries x2, postlude [6, 8)
        self.layers = [
            _MockLoopLayer(dims, is_block_boundary=(i % 2 == 0)) for i in range(8)
        ]
        self.norm = nn.RMSNorm(dims)
        self.args = type(
            "LMArgs",
            (),
            {
                "loop_core": slice(2, 6),
                "loop_config": {"num_passes": 2},
            },
        )()

    def embed(self, tokens):
        return self.embed_tokens(tokens).astype(mx.bfloat16)

    def message_input(self, bank, offset):
        b_bank, normed = bank
        return b_bank.mean(axis=0) + normed * (0.05 * (offset + 1))

    def final_input(self, block_states, normed):
        return (block_states.mean(axis=0) + normed)[..., None, :]

    def __call__(self, tokens):
        h = self.embed(tokens)
        dtype = h.dtype
        blocks = None
        for i in range(0, 2):
            h, blocks = self.layers[i](h, blocks)
        pre_h, pre_blocks = h, blocks
        for repeat in range(self.args.loop_config["num_passes"]):
            bank = None
            if repeat:
                skip = pre_blocks.shape[0] + 1
                bank = (blocks[skip:], layers.unweighted_rms_norm(h.astype(mx.float32)))
                h, blocks = pre_h, pre_blocks
            for offset, i in enumerate(range(2, 6)):
                msg = self.message_input(bank, offset) if bank is not None else None
                h, blocks = self.layers[i](h, blocks, messages=msg)
        for i in range(6, 8):
            h, blocks = self.layers[i](h, blocks)
        normed = layers.unweighted_rms_norm(h.astype(mx.float32))
        return self.norm(self.final_input(blocks, normed)[..., 0, :]).astype(dtype)


class _MockModelWrapper(nn.Module):
    def __init__(self, vocab, dims):
        super().__init__()
        self.language_model = _MockLoopedLanguageModel(vocab, dims)


class _MockInklingModel(nn.Module):
    def __init__(self, vocab=32, unpadded_vocab=28, dims=16):
        super().__init__()
        self.model = _MockModelWrapper(vocab, dims)
        self.lm_head = nn.Linear(dims, vocab, bias=False)
        self.lm_head.weight = (mx.random.normal((vocab, dims)) * 0.2).astype(mx.bfloat16)
        self.args = type(
            "Args",
            (),
            {
                "text": type(
                    "Text",
                    (),
                    {"final_logit_softcapping": 30.0, "unpadded_vocab_size": unpadded_vocab},
                )()
            },
        )()


class KernelTest(unittest.TestCase):
    def _rel_error(self, ref, actual):
        a = ref.astype(mx.float32)
        b = actual.astype(mx.float32)
        return (
            mx.sqrt(mx.sum((a - b).square())) / mx.maximum(mx.sqrt(mx.sum(a.square())), 1e-12)
        ).item()

    def test_flash_attention_multiple_windows(self):
        results = attention.check_operator()
        self.assertEqual({r["window"] for r in results}, {0, 7, 24})
        for row in results:
            self.assertLess(row["gradient_max_abs"], 1e-4)
            self.assertLess(row["output_max_abs"], 1e-4)

    def test_flash_attention_fp32_head_dim_128_threadgroup_bounds(self):
        for window in (0, 32):
            b, h, g, n, d = 1, 8, 4, 48, 128
            arrays = [
                mx.random.normal(s)
                for s in ((b, h, n, d), (b, g, n, d), (b, g, n, d), (b, n, h, 32), (b, n, h))
            ]
            pos = mx.arange(n)
            opts = dict(scale=d**-0.5, window=window, query_positions=pos, key_positions=pos)
            expected = attention.REFERENCE(*arrays, **opts)
            delta = mx.random.normal(expected.shape)
            _, base = mx.vjp(lambda *a: attention.REFERENCE(*a, **opts), arrays, [delta])
            actual, grads = mx.vjp(lambda *a: attention.bounded(*a, **opts), arrays, [delta])
            mx.eval(expected, actual, base, grads)
            self.assertLess(mx.max(mx.abs(expected - actual[0])).item(), 1e-4)
            for a, b_arr in zip(base, grads, strict=True):
                self.assertLess(mx.max(mx.abs(a - b_arr)).item(), 1e-4)

    def test_flash_attention_bf16_fast_backward_parity(self):
        mx.random.seed(11)
        for length, window, rel_ext in ((37, 0, 16), (73, 17, 32), (128, 64, 64)):
            b, h, g, d = 1, 12, 4, 128
            arrays = [
                mx.random.normal((b, h, length, d)).astype(mx.bfloat16),
                mx.random.normal((b, g, length, d)).astype(mx.bfloat16),
                mx.random.normal((b, g, length, d)).astype(mx.bfloat16),
                (mx.random.normal((b, length, h, rel_ext)) * 0.2).astype(mx.bfloat16),
                (mx.random.normal((b, length, h)) * 0.2).astype(mx.bfloat16),
            ]
            dy = mx.random.normal((b, length, h, d)).astype(mx.bfloat16)
            pos = mx.arange(length)
            opts = dict(scale=d**-0.5, window=window, query_positions=pos, key_positions=pos)
            y_ref, g_ref = mx.vjp(lambda *a: attention.REFERENCE(*a, **opts), arrays, [dy])
            y_opt, g_opt = mx.vjp(lambda *a: attention.bounded(*a, **opts), arrays, [dy])
            mx.eval(y_ref, g_ref, y_opt, g_opt)
            self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 5e-3)
            for ref_g, opt_g in zip(g_ref, g_opt, strict=True):
                self.assertLess(self._rel_error(ref_g, opt_g), 1e-2)

    def test_flash_attention_input_validation_and_fallbacks(self):
        b, h, g, n = 1, 4, 2, 16
        # D > 128 falls back to REFERENCE inside bounded() and raises in flash_relative_attention()
        d_big = 136
        arrays_big = [
            mx.random.normal(s)
            for s in ((b, h, n, d_big), (b, g, n, d_big), (b, g, n, d_big), (b, n, h, 8), (b, n, h))
        ]
        pos = mx.arange(n)
        self.assertFalse(attention._can_use_metal(arrays_big[0], arrays_big[1], pos, pos))
        ref_big = attention.REFERENCE(
            *arrays_big, scale=d_big**-0.5, window=0, query_positions=pos, key_positions=pos
        )
        got_big = attention.bounded(
            *arrays_big, scale=d_big**-0.5, window=0, query_positions=pos, key_positions=pos
        )
        mx.eval(ref_big, got_big)
        self.assertTrue(mx.array_equal(ref_big, got_big).item())
        with self.assertRaises(ValueError):
            attention.flash_relative_attention(*arrays_big, scale=d_big**-0.5, window=0)

        # key_len < query length rejected
        q = mx.random.normal((1, 4, 16, 16))
        k_short = mx.random.normal((1, 2, 8, 16))
        v_short = mx.random.normal((1, 2, 8, 16))
        rel = mx.random.normal((1, 16, 4, 8))
        sinks = mx.random.normal((1, 16, 4))
        with self.assertRaises(ValueError):
            attention.flash_relative_attention(q, k_short, v_short, rel, sinks, scale=0.25, window=0)

        # heads not divisible by kv_heads rejected
        k_bad = mx.random.normal((1, 3, 16, 16))
        v_bad = mx.random.normal((1, 3, 16, 16))
        with self.assertRaises(ValueError):
            attention.flash_relative_attention(q, k_bad, v_bad, rel, sinks, scale=0.25, window=0)

        # negative window rejected
        k_ok = mx.random.normal((1, 2, 16, 16))
        v_ok = mx.random.normal((1, 2, 16, 16))
        with self.assertRaises(ValueError):
            attention.flash_relative_attention(q, k_ok, v_ok, rel, sinks, scale=0.25, window=-1)

    def test_softcapped_swiglu_interleaved_forward_and_vjp(self):
        mx.random.seed(0)
        for rows in (1, 5, 64, 259):
            gate_up = mx.random.normal((rows, 128)).astype(mx.bfloat16)
            dy = mx.random.normal((rows, 64)).astype(mx.bfloat16)
            y_ref, g_ref = mx.vjp(
                lambda x: layers._softcapped_swiglu(x[..., 0::2], x[..., 1::2], 30.0, 30.0),
                [gate_up],
                [dy],
            )
            y_opt, g_opt = mx.vjp(
                lambda x: kernels.softcapped_swiglu_interleaved(x, 30.0, 30.0),
                [gate_up],
                [dy],
            )
            mx.eval(y_ref, g_ref, y_opt, g_opt)
            self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 1e-4)
            self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 1e-4)

    def test_depth_attention_forward_and_vjp(self):
        blocks = mx.random.normal((3, 1, 32, 256), dtype=mx.float32)
        partial = mx.random.normal((1, 32, 256), dtype=mx.float32)
        queries = mx.random.normal((4, 256), dtype=mx.float32)
        dy = mx.random.normal((1, 32, 4, 256), dtype=mx.float32)
        with patch.object(kernels.layers, "_use_kernels", lambda: False):
            y_ref, g_ref = mx.vjp(
                lambda b, p, q: kernels._ORIG_DEPTH_ATTENTION(b, p, q),
                [blocks, partial, queries],
                [dy],
            )
            y_opt, g_opt = mx.vjp(
                lambda b, p, q: kernels.depth_attention(b, p, q),
                [blocks, partial, queries],
                [dy],
            )
            mx.eval(y_ref, g_ref, y_opt, g_opt)
        self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 1e-5)
        for ref_g, opt_g in zip(g_ref, g_opt, strict=True):
            self.assertLess(self._rel_error(ref_g, opt_g), 1e-5)

    def test_fast_training_router_forward_and_vjp(self):
        mx.random.seed(0)

        class DummyRouter:
            top_k = 8
            routed_scaling_factor = 2.5
            weight = mx.random.normal((128, 128), dtype=mx.float32) * 0.1
            e_score_correction_bias = mx.random.normal((128,), dtype=mx.float32) * 0.05

        router = DummyRouter()
        hidden = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
        dw = mx.random.normal((1, 32, 8), dtype=mx.float32)
        mx.eval(router.weight, router.e_score_correction_bias, hidden, dw)

        y_ref, g_ref = mx.vjp(lambda x: _reference_router(router, x)[1], [hidden], [dw])
        y_opt, g_opt = mx.vjp(lambda x: kernels.fast_training_router(router, x)[1], [hidden], [dw])
        mx.eval(y_ref, g_ref, y_opt, g_opt)
        self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 1e-6)
        self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 1e-4)

        hidden_f32 = hidden.astype(mx.float32)
        _, g_ref_f32 = mx.vjp(lambda x: _reference_router(router, x)[1], [hidden_f32], [dw])
        _, g_opt_f32 = mx.vjp(
            lambda x: kernels.fast_training_router(router, x)[1], [hidden_f32], [dw]
        )
        mx.eval(g_ref_f32, g_opt_f32)
        self.assertLess(self._rel_error(g_ref_f32[0], g_opt_f32[0]), 1e-6)

    def test_gather_ordered_and_scatter_weighted_sum_forward_and_vjp(self):
        mx.random.seed(3)
        b, length, d_model, top_k = 2, 37, 128, 8
        x = mx.random.normal((b, length, d_model)).astype(mx.bfloat16)
        indices = mx.random.randint(0, 16, (b, length, top_k))
        weights = mx.softmax(mx.random.normal((b, length, top_k), dtype=mx.float32), axis=-1)
        dy = mx.random.normal((b, length, d_model)).astype(mx.bfloat16)
        mx.eval(x, indices, weights, dy)

        def ref_fn(h, w):
            xs, _, inv = checkpointing.ordered_expert_inputs(mx.expand_dims(h, (-2, -3)), indices)
            ys = xs * mx.array(1.5, dtype=h.dtype)
            unpacked = _scatter_unsort(ys, inv, indices.shape).squeeze(-2)
            return (unpacked.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(h.dtype)

        def opt_fn(h, w):
            xs, _, inv, order = kernels.gather_ordered_inputs(h, indices)
            ys = xs * mx.array(1.5, dtype=h.dtype)
            return kernels.scatter_weighted_sum(ys, order, inv, w, h.shape)

        y_ref, g_ref = mx.vjp(ref_fn, [x, weights], [dy])
        y_opt, g_opt = mx.vjp(opt_fn, [x, weights], [dy])
        mx.eval(y_ref, g_ref, y_opt, g_opt)
        self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 1e-4)
        self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 5e-4)
        self.assertLess(self._rel_error(g_ref[1], g_opt[1]), 1e-4)

    def test_short_and_dynamic_short_convolution_forward_and_vjp(self):
        mx.random.seed(5)
        b, length, dims, in_dims, heads = 2, 41, 256, 128, 8
        sconv = layers.ShortConvolution(dims, 4)
        sconv.conv1d.weight = (mx.random.normal(sconv.conv1d.weight.shape) * 0.2).astype(mx.bfloat16)
        x = mx.random.normal((b, length, dims)).astype(mx.bfloat16)
        dy = mx.random.normal((b, length, dims)).astype(mx.bfloat16)
        mx.eval(sconv.conv1d.weight, x, dy)

        y_ref, g_ref = mx.vjp(
            lambda t: kernels._ORIG_SHORT_CONV_CALL(sconv, t, None, None)[0], [x], [dy]
        )
        y_opt, g_opt = mx.vjp(
            lambda t: kernels._fused_short_conv_call(sconv, t, None, None)[0], [x], [dy]
        )
        mx.eval(y_ref, g_ref, y_opt, g_opt)
        self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 5e-3)
        self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 5e-3)

        state = mx.zeros((b, 3, dims), dtype=mx.float32)
        out_cached, window_cached = kernels._fused_short_conv_call(sconv, x, state, None)
        mx.eval(out_cached, window_cached)
        self.assertIsNotNone(window_cached)

        dconv = layers.DynamicShortConvolution(dims, in_dims, heads, 4)
        dconv.static_weight = (mx.random.normal((4, dims)) * 0.2).astype(mx.float32)
        dconv.weight_proj.weight = (mx.random.normal((heads * 4, in_dims)) * 0.1).astype(mx.bfloat16)
        dyn_in = mx.random.normal((b, length, in_dims)).astype(mx.bfloat16)
        mx.eval(dconv.static_weight, dconv.weight_proj.weight, dyn_in)

        y_dref, g_dref = mx.vjp(
            lambda t, d: kernels._ORIG_DYN_SHORT_CONV_CALL(dconv, t, d, None, None)[0],
            [x, dyn_in],
            [dy],
        )
        y_dopt, g_dopt = mx.vjp(
            lambda t, d: kernels._fused_dyn_short_conv_call(dconv, t, d, None, None)[0],
            [x, dyn_in],
            [dy],
        )
        mx.eval(y_dref, g_dref, y_dopt, g_dopt)
        self.assertLess(self._rel_error(y_dref[0], y_dopt[0]), 5e-3)
        self.assertLess(self._rel_error(g_dref[0], g_dopt[0]), 5e-3)
        self.assertLess(self._rel_error(g_dref[1], g_dopt[1]), 5e-3)

    def test_l2_clip_fused_forward_vjp_and_scale_validation(self):
        mx.random.seed(7)
        for heads, dim, thresh in ((8, 128, 4.0), (24, 16, 2.0)):
            x = mx.random.normal((1, 32, heads, dim)).astype(mx.bfloat16) * 0.5
            x[:, :16] = x[:, :16] * 4.0
            dy = mx.random.normal(x.shape).astype(mx.bfloat16)
            scale = (mx.random.normal((heads, dim)) * 0.5 + 1.0).astype(mx.float32)
            mx.eval(x, dy, scale)

            for sc in (None, scale):
                y_ref, g_ref = mx.vjp(
                    lambda t, s=sc: layers._l2_clip(t, 1.0 if s is None else s, thresh), [x], [dy]
                )
                y_opt, g_opt = mx.vjp(
                    lambda t, s=sc: kernels.l2_clip_fused(t, s, thresh), [x], [dy]
                )
                mx.eval(y_ref, g_ref, y_opt, g_opt)
                self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 2e-3)
                self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 2e-3)

        bad_scale = mx.ones((4, 16), dtype=mx.float32)
        with self.assertRaises(ValueError):
            kernels.l2_clip_fused(mx.ones((1, 8, 8, 16), dtype=mx.bfloat16), bad_scale, 2.0)

    def test_fused_message_gate_and_attn_gate_mul_forward_and_vjp(self):
        mx.random.seed(9)
        dims, rank = 256, 32
        gate = layers.MessageGate(dims, rank)
        gate.down_proj.weight = (mx.random.normal((rank, 2 * dims)) * 0.1).astype(mx.bfloat16)
        gate.forget_gate_proj.weight = (mx.random.normal((dims, rank)) * 0.1).astype(mx.float32)
        gate.message_gate_proj.weight = (mx.random.normal((dims, rank)) * 0.1).astype(mx.float32)
        gate.freeze()
        h = mx.random.normal((1, 48, dims), dtype=mx.float32)
        m = mx.random.normal((1, 48, dims), dtype=mx.float32)
        dy = mx.random.normal((1, 48, dims), dtype=mx.float32)
        mx.eval(gate.parameters(), h, m, dy)

        y_ref, g_ref = mx.vjp(
            lambda a, b: kernels._ORIG_MESSAGE_GATE_CALL(gate, a, b), [h, m], [dy]
        )
        y_opt, g_opt = mx.vjp(
            lambda a, b: kernels._fused_message_gate_call(gate, a, b), [h, m], [dy]
        )
        mx.eval(y_ref, g_ref, y_opt, g_opt)
        self.assertIn("_fused_mg_cache", gate.__dict__)
        self.assertLess(self._rel_error(y_ref[0], y_opt[0]), 5e-3)
        self.assertLess(self._rel_error(g_ref[0], g_opt[0]), 5e-3)
        self.assertLess(self._rel_error(g_ref[1], g_opt[1]), 5e-3)

        kernels.clear_message_gate_cache()
        self.assertNotIn("_fused_mg_cache", gate.__dict__)

        ax = mx.random.normal((1, 48, dims)).astype(mx.bfloat16)
        ag = mx.random.normal((1, 48, dims)).astype(mx.bfloat16)
        ad = mx.random.normal((1, 48, dims)).astype(mx.bfloat16)
        mx.eval(ax, ag, ad)
        ay_ref, ag_ref = mx.vjp(
            lambda x, g: (x.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))).astype(g.dtype),
            [ax, ag],
            [ad],
        )
        ay_opt, ag_opt = mx.vjp(kernels.attn_gate_mul, [ax, ag], [ad])
        mx.eval(ay_ref, ag_ref, ay_opt, ag_opt)
        self.assertLess(self._rel_error(ay_ref[0], ay_opt[0]), 2e-3)
        self.assertLess(self._rel_error(ag_ref[0], ag_opt[0]), 2e-3)
        self.assertLess(self._rel_error(ag_ref[1], ag_opt[1]), 2e-3)

    def test_cast_lora_bfloat16(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = LoRALinear.from_base(nn.Linear(32, 32, bias=False), r=4, dropout=0.05)
                self.moe = LoRASwitchLinear.from_base(
                    SwitchLinear(32, 32, 4, bias=False), r=4, dropout=0.05
                )

        net = Net()
        net.freeze()
        net.attn.unfreeze(keys=["lora_a", "lora_b"])
        net.moe.unfreeze(keys=["lora_a", "lora_b"])
        self.assertEqual(net.attn.lora_a.dtype, mx.float32)
        self.assertEqual(net.moe.lora_a.dtype, mx.float32)
        changed = kernels.cast_lora_bfloat16(net)
        self.assertEqual(changed, 2)
        self.assertEqual(net.attn.lora_a.dtype, mx.bfloat16)
        self.assertEqual(net.attn.lora_b.dtype, mx.bfloat16)
        self.assertEqual(net.moe.lora_a.dtype, mx.bfloat16)
        self.assertEqual(net.moe.lora_b.dtype, mx.bfloat16)
        self.assertIsInstance(net.moe.dropout, nn.Dropout)
        kernels.cast_lora_bfloat16(net, expert_slot_dropout=False)
        x = mx.ones((16, 1, 32), dtype=mx.bfloat16)
        self.assertTrue(mx.array_equal(net.moe.dropout(x), x).item())

    def test_projected_loss_chunked_matches_unchunked(self):
        mx.random.seed(13)

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(64, 512, bias=False)
                self.lm_head.weight = (mx.random.normal((512, 64)) * 0.2).astype(mx.bfloat16)
                self.lm_head.freeze()
                self.args = type(
                    "Args",
                    (),
                    {
                        "text": type(
                            "Text", (), {"final_logit_softcapping": 30.0, "unpadded_vocab_size": 480}
                        )()
                    },
                )()

        model = DummyModel()
        hidden = mx.random.normal((1, 700, 64)).astype(mx.bfloat16)
        tokens = mx.random.randint(0, 480, (1, 701))
        mx.eval(model.lm_head.weight, hidden, tokens)
        start, end = 53, 652  # span_len = 600, non-multiple of chunk_size=128

        for decomposed in (False, True):
            (loss_ref,), (g_ref,) = mx.vjp(
                lambda h: checkpointing.softcapped_cross_entropy_loss(
                    model, h, tokens, start=start, end=end, decomposed=decomposed, fused=False
                )[0],
                [hidden],
                [mx.array(1.0, dtype=mx.float32)],
            )
            (loss_fused,), (g_fused,) = mx.vjp(
                lambda h: checkpointing.softcapped_cross_entropy_loss(
                    model, h, tokens, start=start, end=end, decomposed=decomposed, fused=True
                )[0],
                [hidden],
                [mx.array(1.0, dtype=mx.float32)],
            )
            loss_chunked, n_chunked, g_chunked = checkpointing.projected_loss_and_grad(
                model, hidden, tokens, start=start, end=end, chunk_size=128
            )
            mx.eval(loss_ref, g_ref, loss_fused, g_fused, loss_chunked, n_chunked, g_chunked)
            self.assertEqual(n_chunked.item(), end - start + 1)
            self.assertLess(abs(loss_ref.item() - loss_fused.item()), 1e-4)
            self.assertLess(abs(loss_ref.item() - loss_chunked.item()), 1e-4)
            self.assertLess(self._rel_error(g_ref, g_fused), 5e-4)
            self.assertLess(self._rel_error(g_ref, g_chunked), 5e-4)
            self.assertEqual(mx.max(mx.abs(g_chunked[:, : start - 1])).item(), 0.0)
            self.assertEqual(mx.max(mx.abs(g_chunked[:, end:])).item(), 0.0)

    def test_projected_loss_edge_cases_batched_quantized_trainable_and_target_bounds(self):
        mx.random.seed(19)

        class DummyModel(nn.Module):
            def __init__(self, head):
                super().__init__()
                self.lm_head = head
                self.args = type(
                    "Args",
                    (),
                    {
                        "text": type(
                            "Text", (), {"final_logit_softcapping": 30.0, "unpadded_vocab_size": 120}
                        )()
                    },
                )()

        dense = nn.Linear(64, 128, bias=False)
        dense.weight = (mx.random.normal((128, 64)) * 0.2).astype(mx.bfloat16)
        dense.freeze()
        m_dense = DummyModel(dense)
        hidden_b2 = mx.random.normal((2, 40, 64)).astype(mx.bfloat16)
        tokens_b2 = mx.random.randint(0, 120, (2, 41))
        (l_ref,), (g_ref,) = mx.vjp(
            lambda h: checkpointing.softcapped_cross_entropy_loss(
                m_dense, h, tokens_b2, start=5, end=34, decomposed=False, fused=False
            )[0],
            [hidden_b2],
            [mx.array(1.0, dtype=mx.float32)],
        )
        l_ch, n_ch, g_ch = checkpointing.projected_loss_and_grad(
            m_dense, hidden_b2, tokens_b2, start=5, end=34, chunk_size=12
        )
        mx.eval(l_ref, g_ref, l_ch, n_ch, g_ch)
        self.assertEqual(n_ch.item(), 2 * 30)
        self.assertLess(abs(l_ref.item() - l_ch.item()), 1e-4)
        self.assertLess(self._rel_error(g_ref, g_ch), 5e-4)

        qhead = nn.QuantizedLinear(64, 128, bias=False, group_size=64, bits=4)
        qhead.freeze()
        m_q = DummyModel(qhead)
        l_q, n_q, g_q = checkpointing.projected_loss_and_grad(
            m_q, hidden_b2[:1], tokens_b2[:1], start=5, end=20, chunk_size=8
        )
        mx.eval(l_q, n_q, g_q)
        self.assertEqual(n_q.item(), 16)
        self.assertTrue(mx.all(mx.isfinite(g_q)).item())

        dense.unfreeze()
        with self.assertRaises(ValueError):
            checkpointing.projected_loss_and_grad(
                m_dense, hidden_b2[:1], tokens_b2[:1], start=5, end=20, chunk_size=8
            )
        dense.freeze()

        bad_tokens = mx.array(tokens_b2[:1])
        bad_tokens[0, 6] = 120
        with self.assertRaises(ValueError):
            checkpointing.projected_loss_and_grad(
                m_dense, hidden_b2[:1], bad_tokens, start=5, end=20, chunk_size=8
            )

        bad_logits = mx.zeros((1, 4, 32), dtype=mx.bfloat16)
        with self.assertRaises(ValueError):
            kernels.fused_softcap_cross_entropy(
                bad_logits, mx.array([[0.75, 1.0, 2.0, 3.0]], dtype=mx.float32), 30.0
            )
        oob_loss = kernels.fused_softcap_cross_entropy(
            bad_logits, mx.array([[0, 2**32, -1, 32]], dtype=mx.int64), 30.0
        )
        mx.eval(oob_loss)
        self.assertTrue(mx.isfinite(oob_loss[0, 0]).item())
        self.assertTrue(mx.isnan(oob_loss[0, 1]).item())
        self.assertTrue(mx.isnan(oob_loss[0, 2]).item())
        self.assertTrue(mx.isnan(oob_loss[0, 3]).item())

        compiled_ce = mx.compile(lambda l, t: kernels.fused_softcap_cross_entropy(l, t, 30.0))
        c_out = compiled_ce(bad_logits, mx.array([[0, 1, 2, 3]], dtype=mx.int32))
        mx.eval(c_out)
        self.assertTrue(mx.all(mx.isfinite(c_out)).item())

    def test_kernel_guards_for_trainable_gates_cached_conv_and_cpu_gather(self):
        mx.random.seed(23)

        x_empty = mx.zeros((1, 0, 16), dtype=mx.bfloat16)
        idx_empty = mx.zeros((1, 0, 2), dtype=mx.int32)
        out4 = kernels.gather_ordered_inputs(x_empty, idx_empty)
        self.assertEqual(len(out4), 4)
        self.assertEqual(out4[0].shape, (0, 1, 16))
        with mx.stream(mx.cpu), patch.object(kernels, "_use_metal", lambda: False):
            x_cpu = mx.random.normal((1, 4, 16))
            idx_cpu = mx.array([[[0, 1], [1, 0], [0, 1], [1, 0]]], dtype=mx.int32)
            cpu_out = kernels.gather_ordered_inputs(x_cpu, idx_cpu)
            self.assertEqual(len(cpu_out), 4)
            self.assertEqual(cpu_out[0].shape, (8, 1, 16))

        sclip = layers.ScaledL2Clip(4, 16, 1.0)
        mg = layers.MessageGate(32, 16)
        mg.freeze()
        sconv = layers.ShortConvolution(32, 4)
        sconv.conv1d.weight = sconv.conv1d.weight.astype(mx.bfloat16)
        dconv = layers.DynamicShortConvolution(32, 16, 4, 4)

        kernels.install_training_kernels(moe_chunk_size=0)
        try:
            xs = mx.random.normal((1, 4, 4, 16)).astype(mx.bfloat16) * 2.0
            _, g_sclip = nn.value_and_grad(
                sclip, lambda m: m(xs).astype(mx.float32).square().sum()
            )(sclip)
            mx.eval(g_sclip)
            self.assertGreater(mx.linalg.norm(g_sclip["scale"]).item(), 0.0)

            xh = mx.random.normal((1, 6, 32)).astype(mx.bfloat16)
            xd = mx.random.normal((1, 6, 16)).astype(mx.bfloat16)
            y_sc, w_sc = sconv(xh, None, None)
            y_dc, w_dc = dconv(xh, xd, None, None)
            self.assertEqual(w_sc.shape, (1, 9, 32))
            self.assertEqual(w_dc.shape, (1, 9, 32))
            self.assertEqual(y_sc.shape, xh.shape)
            self.assertEqual(y_dc.shape, xh.shape)
            _, g_sc_w = mx.value_and_grad(lambda t: sconv(t, None, None)[1].sum())(xh)
            _, g_dc_w = mx.value_and_grad(lambda t: dconv(t, xd, None, None)[1].sum())(xh)
            mx.eval(g_sc_w, g_dc_w)
            self.assertAlmostEqual(g_sc_w.astype(mx.float32).sum().item(), float(xh.size), places=1)
            self.assertAlmostEqual(g_dc_w.astype(mx.float32).sum().item(), float(xh.size), places=1)

            h32 = mx.random.normal((1, 4, 32))
            m32 = mx.random.normal((1, 4, 32))
            y_before = mg(h32, m32)
            mx.eval(y_before)
            mg.forget_gate_proj.weight[0, 0] = mg.forget_gate_proj.weight[0, 0] + 2.5
            kernels.clear_message_gate_cache()
            y_after = mg(h32, m32)
            y_ref = kernels._ORIG_MESSAGE_GATE_CALL(mg, h32, m32)
            mx.eval(y_after, y_ref)
            self.assertLess(self._rel_error(y_after, y_ref), 1e-4)

            mg.forget_gate_proj = LoRALinear.from_base(mg.forget_gate_proj, r=2, dropout=0.0)
            mg.forget_gate_proj.unfreeze(keys=["lora_a", "lora_b"])
            _, g_mg = nn.value_and_grad(mg, lambda mod: mod(h32, m32).square().sum())(mg)
            mx.eval(g_mg)
            self.assertGreater(mx.linalg.norm(g_mg["forget_gate_proj"]["lora_b"]).item(), 0.0)
        finally:
            kernels.restore_training_kernels()

    def test_fused_experts_small_tail_uses_ordered_sort(self):
        calls = []

        def tracked_sort(x, indices):
            calls.append(indices.size)
            return checkpointing.ordered_expert_inputs(x, indices)

        class DummyExperts:
            act_fn = type("Act", (), {"gate_softcap": 4.0, "up_softcap": 25.0})()

            def gate_up_proj(self, x, idx, sorted_indices=False):
                self.gate_sorted = sorted_indices
                return mx.repeat(x, 2, axis=-1)

            def down_proj(self, x, idx, sorted_indices=False):
                self.down_sorted = sorted_indices
                return x

        experts = DummyExperts()
        x = mx.random.normal((1, 5, 16)).astype(mx.bfloat16)
        indices = mx.random.randint(0, 8, (1, 5, 8))
        with patch.object(layers, "_gather_sort", tracked_sort):
            out = kernels._fused_experts_call(experts, x, indices)
            mx.eval(out)
        self.assertEqual(calls, [40])
        self.assertTrue(experts.gate_sorted and experts.down_sorted)

    def test_ordered_expert_inputs_matches_native_gather_sort(self):
        x = mx.random.normal((2, 19, 1, 1, 8))
        ids = mx.random.randint(0, 16, (2, 19, 4))
        forward = _gather_sort(x, ids)
        actual = checkpointing.ordered_expert_inputs(x, ids)
        for a, b in zip(forward, actual, strict=True):
            self.assertTrue(mx.array_equal(a, b).item())
        cot = mx.random.normal(forward[0].shape)
        _, ref = mx.vjp(lambda t: _gather_sort(t, ids)[0], [x], [cot])
        _, got = mx.vjp(lambda t: checkpointing.ordered_expert_inputs(t, ids)[0], [x], [cot])
        self.assertLess(mx.max(mx.abs(ref[0] - got[0])).item(), 1e-5)

    def test_projection_and_checkpoint_patches_are_idempotent_and_restorable(self):
        orig_linear = nn.Linear.__call__
        orig_lora = LoRALinear.__call__
        orig_attn = layers.FullAttention.__call__
        orig_drop = nn.Dropout.__call__

        class Block(nn.Module):
            def __call__(self, x):
                return x

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [Block()]

        orig_block = Block.__call__
        net = Net()
        try:
            checkpointing.accumulate_projection_inputs()
            patched_linear = nn.Linear.__call__
            checkpointing.accumulate_projection_inputs()
            self.assertIs(nn.Linear.__call__, patched_linear)
            checkpointing.checkpoint_training_layers(net)
            checkpointing.checkpoint_training_layers(net)
        finally:
            checkpointing.restore_projection_inputs()
            checkpointing.restore_checkpoint_layers()
        self.assertIs(nn.Linear.__call__, orig_linear)
        self.assertIs(LoRALinear.__call__, orig_lora)
        self.assertIs(layers.FullAttention.__call__, orig_attn)
        self.assertIs(nn.Dropout.__call__, orig_drop)
        self.assertIs(Block.__call__, orig_block)

    def test_install_and_restore_training_kernels_are_idempotent(self):
        kernels.restore_training_kernels()
        try:
            kernels.install_training_kernels(moe_chunk_size=1024)
            kernels.install_training_kernels(moe_chunk_size=2048)
            self.assertIs(layers._depth_attention, kernels.depth_attention)
            self.assertIs(layers.TopKRouter.__call__, kernels.fast_training_router)
            self.assertIs(layers.ShortConvolution.__call__, kernels._fused_short_conv_call)
            self.assertIs(
                layers.DynamicShortConvolution.__call__, kernels._fused_dyn_short_conv_call
            )
            self.assertIs(layers.L2Clip.__call__, kernels._fused_l2_clip_call)
            self.assertIs(layers.ScaledL2Clip.__call__, kernels._fused_scaled_l2_clip_call)
            self.assertIs(layers.MessageGate.__call__, kernels._fused_message_gate_call)
            self.assertIs(layers.Attention._attend, kernels._fused_attend)
            kernels.install_training_kernels(moe_chunk_size=0)
            self.assertIs(layers.SparseMoeBlock.__call__, kernels._fused_moe_call)
        finally:
            kernels.restore_training_kernels()
        self.assertIs(layers._depth_attention, kernels._ORIG_DEPTH_ATTENTION)
        self.assertIs(layers.Experts.__call__, kernels._ORIG_EXPERTS_CALL)
        self.assertIs(layers.TopKRouter.__call__, kernels._ORIG_ROUTER_CALL)
        self.assertIs(layers.SparseMoeBlock.__call__, kernels._ORIG_MOE_CALL)
        self.assertIs(layers.ShortConvolution.__call__, kernels._ORIG_SHORT_CONV_CALL)
        self.assertIs(
            layers.DynamicShortConvolution.__call__, kernels._ORIG_DYN_SHORT_CONV_CALL
        )
        self.assertIs(layers.L2Clip.__call__, kernels._ORIG_L2_CLIP_CALL)
        self.assertIs(layers.ScaledL2Clip.__call__, kernels._ORIG_SCALED_L2_CLIP_CALL)
        self.assertIs(layers.MessageGate.__call__, kernels._ORIG_MESSAGE_GATE_CALL)
        self.assertIs(layers.Attention._attend, kernels._ORIG_ATTEND)

    def test_training_patches_context_and_rollback_on_error(self):
        mock_model = _MockInklingModel()
        orig_use = layers._use_kernels
        orig_gather = layers._gather_sort
        orig_attn = layers._attention_reference

        with patches.training_patches(mock_model, moe_chunk_size=0):
            self.assertIs(layers._attention_reference, attention.bounded)
            self.assertIs(layers.SparseMoeBlock.__call__, kernels._fused_moe_call)

        self.assertIs(layers._use_kernels, orig_use)
        self.assertIs(layers._gather_sort, orig_gather)
        self.assertIs(layers._attention_reference, orig_attn)
        self.assertIs(layers.SparseMoeBlock.__call__, kernels._ORIG_MOE_CALL)

        # Failed enable_training_patches must leave globals completely untouched
        with patch.object(
            kernels, "install_training_kernels", side_effect=RuntimeError("boom")
        ):
            with self.assertRaises(RuntimeError):
                patches.enable_training_patches(mock_model)
        self.assertIs(layers._use_kernels, orig_use)
        self.assertIs(layers._gather_sort, orig_gather)
        self.assertIs(layers._attention_reference, orig_attn)
        self.assertIs(layers.SparseMoeBlock.__call__, kernels._ORIG_MOE_CALL)

    def test_staged_grad_matches_value_and_grad_and_validates_inputs(self):
        mx.random.seed(29)
        model = _MockInklingModel(vocab=32, unpadded_vocab=28, dims=16)
        model.freeze()
        # Leave layer 1 frozen to exercise partial-layer LoRA / empty-layer handling
        for idx, layer in enumerate(model.model.language_model.layers):
            if idx != 1:
                layer.proj.unfreeze()

        tokens = mx.random.randint(0, 28, (2, 18), dtype=mx.int32)
        mx.eval(model.parameters(), tokens)

        def ref_loss_fn(m, t):
            hidden = m.model.language_model(t[:, :-1])
            return checkpointing.softcapped_cross_entropy_loss(
                m, hidden, t, start=4, end=15, decomposed=True, fused=True
            )

        (ref_loss, ref_count), ref_grads = nn.value_and_grad(model, ref_loss_fn)(model, tokens)
        (st_loss, st_count), st_grads = checkpointing.staged_grad(
            model, tokens, start=4, end=15, loss_chunk_size=5
        )
        mx.eval(ref_loss, ref_count, ref_grads, st_loss, st_count, st_grads)

        self.assertEqual(ref_count.item(), 2 * 12)
        self.assertEqual(st_count.item(), 2 * 12)
        self.assertLess(abs(ref_loss.item() - st_loss.item()), 1e-4)
        ref_flat = dict(tree_flatten(ref_grads))
        st_flat = dict(tree_flatten(st_grads))
        self.assertEqual(set(ref_flat.keys()), set(st_flat.keys()))
        for key in ref_flat:
            self.assertLess(self._rel_error(ref_flat[key], st_flat[key]), 5e-4)

        # Custom loss_fn (scalar and tuple returns)
        def custom_loss(m, hidden, t):
            del m, t
            return hidden.astype(mx.float32).square().mean(), mx.array(7)

        (c_loss, c_count), c_grads = checkpointing.staged_grad(
            model, tokens, start=4, end=15, loss_fn=custom_loss
        )
        mx.eval(c_loss, c_count, c_grads)
        self.assertEqual(c_count.item(), 7)
        self.assertEqual(set(dict(tree_flatten(c_grads)).keys()), set(ref_flat.keys()))

        # Up-front input validation
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens[0])
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens, start=0, end=10)
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens, start=10, end=5)
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens, start=1, end=18)
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens, loss_chunk_size=-1)

        # Unfrozen non-layer parameter rejected up front
        model.lm_head.unfreeze()
        with self.assertRaises(ValueError):
            checkpointing.staged_grad(model, tokens, start=4, end=15)
        model.lm_head.freeze()

    def test_checkpoint_reuses_forward_dropout_mask(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(0.05)

            def __call__(self, x):
                return self.dropout(x)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [Block()]

        model = Network()
        x = mx.ones((4000,))
        try:
            checkpointing.checkpoint_training_layers(model)
            values, grads = mx.vjp(model.layers[0], [x], [x])
            self.assertTrue(mx.array_equal(values[0], grads[0]).item())
            self.assertGreater(mx.sum(values[0] == 0).item(), 0)
        finally:
            checkpointing.restore_checkpoint_layers()

    def test_checkpoint_multi_call_dropout_uses_distinct_replayed_masks(self):
        class ChunkedBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(0.5)

            def __call__(self, x):
                first = self.dropout(x[:2000])
                second = self.dropout(x[2000:])
                return mx.concatenate([first, second], axis=0)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [ChunkedBlock()]

        model = Network()
        x = mx.ones((4000,))
        try:
            checkpointing.checkpoint_training_layers(model)
            values, grads = mx.vjp(model.layers[0], [x], [x])
            mx.eval(values, grads)
            self.assertTrue(mx.array_equal(values[0], grads[0]).item())
            self.assertFalse(mx.array_equal(values[0][:2000], values[0][2000:]).item())
        finally:
            checkpointing.restore_checkpoint_layers()


if __name__ == "__main__":
    unittest.main()
