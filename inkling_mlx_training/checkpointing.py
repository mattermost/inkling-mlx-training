# Copyright 2026 Mattermost, Inc.
# Licensed under the Apache License, Version 2.0.

"""In-memory staged activation checkpointing and deterministic replay helpers for Inkling-2-Mini."""

from contextvars import ContextVar

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models.inkling2 import layers
from mlx_lm.models.inkling2.layers import unweighted_rms_norm
from mlx_lm.tuner.lora import LoRALinear

from .kernels import fused_softcap_cross_entropy

VISIT_KEY = ContextVar("inkling_visit_key", default=None)
STAGED = ContextVar("inkling_staged", default=False)
_DROPOUT_KEYS = ContextVar("inkling_adapter_dropout_keys", default={})
_DROPOUT_CALLS = ContextVar("inkling_adapter_dropout_calls", default=None)

_ORIG_PROJECTION_CALLS = {}
_ORIG_CHECKPOINT_DROPOUT = None
_ORIG_CHECKPOINT_LAYERS = {}

DEFAULT_LOSS_CHUNK_SIZE = 256


def cross_entropy_parts(logits, targets):
    """Decomposed cross-entropy avoiding fused strided-slice numerical edge cases."""
    selected = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return mx.logsumexp(logits, axis=-1) - selected


def _unpadded_head_logits(model, h_slice, unpadded):
    head = model.lm_head
    if type(head) is nn.Linear and getattr(head, "bias", None) is None:
        return h_slice @ head.weight[:unpadded].T
    return head(h_slice)[..., :unpadded]


def softcapped_cross_entropy_loss(
    model,
    hidden,
    tokens,
    *,
    start=1,
    end=None,
    decomposed=True,
    fused=None,
):
    """Apply Inkling's lm_head and FP32 final logit softcap over the supervised token span.

    Args:
        model: Loaded Inkling-2-Mini model.
        hidden: Final decoder hidden states of shape ``(B, L - 1, D)``.
        tokens: Full token sequence of shape ``(B, L)``.
        start: First supervised target index in ``tokens`` (1-indexed; default predicts from token 1).
        end: Inclusive last supervised target index in ``tokens`` (defaults to ``tokens.shape[1] - 1``).
        decomposed: Use decomposed logsumexp cross-entropy when running the unfused fallback.
        fused: Override Metal fused softcap cross-entropy dispatch (defaults to ``bool(decomposed)``).

    Returns:
        Tuple ``(mean_loss, supervised_token_count)``.
    """
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2-D tokens array (B, L), got shape {tokens.shape}")
    seq_len = tokens.shape[1]
    if end is None:
        end = seq_len - 1
    if not (0 < start <= end < seq_len):
        raise ValueError(f"Expected 0 < start <= end < {seq_len}, got start={start}, end={end}")

    config = model.args.text
    cap = config.final_logit_softcapping
    unpadded = config.unpadded_vocab_size
    total_tokens = hidden.shape[0] * (end - start + 1)
    targets = tokens[:, start : end + 1]
    use_fused = bool(decomposed) if fused is None else bool(fused)

    if use_fused and mx.default_device() == mx.gpu and mx.metal.is_available():
        logits = _unpadded_head_logits(model, hidden[:, start - 1 : end], unpadded)
        losses = fused_softcap_cross_entropy(logits, targets, cap)
        return losses.mean(), mx.array(total_tokens)

    # Align projection slice to 128-token tiles to match native matmul tiling.
    left = (start - 1) // 128 * 128
    right = min(hidden.shape[1], (end + 127) // 128 * 128)
    logits = model.lm_head(hidden[:, left:right]).astype(mx.float32)
    logits = mx.tanh(logits / cap) * cap
    logits = logits[:, start - 1 - left : end - left, :unpadded]
    calc = cross_entropy_parts if decomposed else nn.losses.cross_entropy
    losses = calc(logits, targets).astype(mx.float32)
    return losses.mean(), mx.array(total_tokens)


def projected_loss_and_grad(
    model,
    hidden,
    tokens,
    start=1,
    end=None,
    *,
    chunk_size=DEFAULT_LOSS_CHUNK_SIZE,
):
    """Eagerly tile lm_head + fused softcap cross-entropy outside ``mx.vjp``.

    Evaluating each tile outside ``mx.vjp`` keeps vocabulary logit scratch bounded at
    ``~0.19 GiB`` per 256-token chunk regardless of supervised span length.

    Args:
        model: Loaded Inkling-2-Mini model with a frozen ``lm_head``.
        hidden: Final decoder hidden states of shape ``(B, L - 1, D)``.
        tokens: Full token sequence of shape ``(B, L)``.
        start: First supervised target index in ``tokens`` (1-indexed).
        end: Inclusive last supervised target index in ``tokens`` (defaults to ``L - 1``).
        chunk_size: Sequence tile size (``256`` by default; ``0`` processes the full span at once).

    Returns:
        Tuple ``(mean_loss, supervised_token_count, hidden_grad)``.
    """
    if tree_flatten(model.lm_head.trainable_parameters()):
        raise ValueError("projected_loss_and_grad requires a frozen lm_head")
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2-D tokens array (B, L), got shape {tokens.shape}")
    seq_len = tokens.shape[1]
    if end is None:
        end = seq_len - 1
    if not (0 < start <= end < seq_len):
        raise ValueError(f"Invalid supervised span [{start}, {end}] for length {seq_len}")
    if chunk_size < 0:
        raise ValueError(f"chunk_size must be >= 0, got {chunk_size}")

    config = model.args.text
    cap = config.final_logit_softcapping
    unpadded = config.unpadded_vocab_size
    span_len = end - start + 1
    total_tokens = hidden.shape[0] * span_len
    step = span_len if chunk_size == 0 else chunk_size
    h_span = hidden[:, start - 1 : end]
    targets = tokens[:, start : end + 1]
    if not mx.issubdtype(targets.dtype, mx.integer):
        raise ValueError(f"targets must have an integer dtype, got {targets.dtype}")
    if targets.size > 0 and bool(mx.any((targets < 0) | (targets >= unpadded)).item()):
        raise ValueError(f"Target indices must be in [0, {unpadded})")
    scale = mx.array(1.0 / total_tokens, dtype=mx.float32)

    total_loss = mx.array(0.0, dtype=mx.float32)
    dh_parts = []
    for lo in range(0, span_len, step):
        hi = min(span_len, lo + step)
        h_tile = h_span[:, lo:hi]
        t_tile = targets[:, lo:hi]

        def tile_fn(h, t=t_tile):
            logits = _unpadded_head_logits(model, h, unpadded)
            return fused_softcap_cross_entropy(logits, t, cap).sum()

        (loss_part,), (dh_tile,) = mx.vjp(tile_fn, [h_tile], [scale])
        mx.eval(loss_part, dh_tile)
        total_loss = total_loss + loss_part
        dh_parts.append(dh_tile)

    dh_span = dh_parts[0] if len(dh_parts) == 1 else mx.concatenate(dh_parts, axis=1)
    prefix = mx.zeros((hidden.shape[0], start - 1, hidden.shape[2]), dtype=dh_span.dtype)
    suffix = mx.zeros(
        (hidden.shape[0], hidden.shape[1] - end, hidden.shape[2]), dtype=dh_span.dtype
    )
    dh_full = mx.concatenate([prefix, dh_span, suffix], axis=1)
    return total_loss / total_tokens, mx.array(total_tokens), dh_full


def ordered_expert_inputs(x, indices):
    """Gather routed tokens and accumulate repeated-token adjoints in a fixed FP32 order."""
    selections = indices.shape[-1]
    experts = indices.flatten()
    order = mx.argsort(experts)
    inverse = mx.argsort(order)

    @mx.custom_function
    def gather(t):
        return t.flatten(0, -3)[order // selections]

    @gather.vjp
    def backward(t, cotangent, output):
        original = cotangent[inverse]
        grouped = original.reshape(-1, selections, *original.shape[1:])
        return grouped.astype(mx.float32).sum(axis=1).reshape(t.shape).astype(t.dtype)

    return gather(x), experts[order], inverse


def accumulate_projection_inputs():
    """Accumulate adjoints from parallel attention projections in FP32 at their shared inputs."""
    if _ORIG_PROJECTION_CALLS:
        return

    input_dtypes = ContextVar("inkling_shared_input_dtypes", default={})

    def round_input(original):
        def project(module, x, *args, **kwargs):
            dtype = input_dtypes.get().get(id(x))
            if dtype is not None:
                x = x.astype(dtype)
            return original(module, x, *args, **kwargs)

        return project

    for cls in (LoRALinear, nn.Linear, nn.QuantizedLinear):
        _ORIG_PROJECTION_CALLS[cls] = cls.__call__
        cls.__call__ = round_input(cls.__call__)

    def with_shared_inputs(original):
        def attend(module, q, k, v, **kwargs):
            promoted = {id(x): x.astype(mx.float32) for x in (q, k, v)}
            token = input_dtypes.set({id(promoted[id(x)]): x.dtype for x in (q, k, v)})
            try:
                return original(module, *(promoted[id(x)] for x in (q, k, v)), **kwargs)
            finally:
                input_dtypes.reset(token)

        return attend

    for cls in (layers.SlidingAttention, layers.FullAttention):
        _ORIG_PROJECTION_CALLS[cls] = cls.__call__
        cls.__call__ = with_shared_inputs(cls.__call__)


def restore_projection_inputs():
    """Restore original projection and attention call methods."""
    for cls, original in list(_ORIG_PROJECTION_CALLS.items()):
        cls.__call__ = original
    _ORIG_PROJECTION_CALLS.clear()


def checkpoint_training_layers(model, *, materialize=False):
    """Give each decoder visit deterministic per-call dropout keys replayed on rematerialization."""
    global _ORIG_CHECKPOINT_DROPOUT

    @mx.custom_function
    def boundary(x):
        return x

    @boundary.vjp
    def boundary_backward(x, dy, output):
        mx.eval(dy)
        return dy

    def materialized(x):
        if not isinstance(x, mx.array):
            return x
        mx.eval(x)
        return boundary(x)

    if _ORIG_CHECKPOINT_DROPOUT is None:
        _ORIG_CHECKPOINT_DROPOUT = nn.Dropout.__call__
    original_dropout = _ORIG_CHECKPOINT_DROPOUT

    def dropout(module, x):
        mod_id = id(module)
        key = _DROPOUT_KEYS.get().get(mod_id)
        if key is None or not module.training or module._p_1 == 1:
            return original_dropout(module, x)
        counts = _DROPOUT_CALLS.get()
        if counts is not None:
            call_idx = counts.get(mod_id, 0)
            counts[mod_id] = call_idx + 1
            if call_idx > 0:
                key = mx.random.split(key, num=call_idx + 1)[-1]
        mask = mx.random.bernoulli(module._p_1, x.shape, key=key)
        return (mask * x) * (1 / module._p_1)

    nn.Dropout.__call__ = dropout

    def checkpointed(original):
        def call(layer, *args, **kwargs):
            drops = [
                id(v)
                for _, v in layer.named_modules()
                if isinstance(v, nn.Dropout) and v.training and v._p_1 < 1
            ]
            keys = {}
            if drops:
                visit = VISIT_KEY.get()
                if visit is None:
                    visit = mx.random.randint(0, 2**31 - 1, shape=(2,), dtype=mx.uint32)
                keys = dict(zip(drops, mx.random.split(visit, num=len(drops)), strict=True))

            def compute(params, *a, **kw):
                layer.update(params)
                ctx = _DROPOUT_KEYS.set(keys)
                call_ctx = _DROPOUT_CALLS.set({})
                try:
                    return original(layer, *a, **kw)
                finally:
                    _DROPOUT_CALLS.reset(call_ctx)
                    _DROPOUT_KEYS.reset(ctx)

            evaluate = compute if STAGED.get() else mx.checkpoint(compute)
            result = evaluate(layer.trainable_parameters(), *args, **kwargs)
            return tree_map(materialized, result) if materialize else result

        return call

    for cls in {type(layer) for layer in model.layers}:
        original = _ORIG_CHECKPOINT_LAYERS.setdefault(cls, cls.__call__)
        cls.__call__ = checkpointed(original)


def restore_checkpoint_layers():
    """Restore original dropout and decoder-layer call methods."""
    global _ORIG_CHECKPOINT_DROPOUT
    if _ORIG_CHECKPOINT_DROPOUT is not None:
        nn.Dropout.__call__ = _ORIG_CHECKPOINT_DROPOUT
        _ORIG_CHECKPOINT_DROPOUT = None
    for cls, original in list(_ORIG_CHECKPOINT_LAYERS.items()):
        cls.__call__ = original
    _ORIG_CHECKPOINT_LAYERS.clear()


def staged_grad(
    model,
    tokens,
    *,
    start=1,
    end=None,
    loss_fn=None,
    loss_chunk_size=DEFAULT_LOSS_CHUNK_SIZE,
):
    """Compute loss and adapter gradients across all 48 visits with in-memory checkpoints.

    Checkpoints store each visit's hidden state plus only the newly appended block slice at
    block-boundary layers, deduplicating unchanged ``block_states`` prefixes while preserving
    the exact FP32 VJP accumulation graph of the unrolled decoder. By default, the final
    projection and softcapped cross-entropy are eagerly tiled outside ``mx.vjp`` via
    :func:`projected_loss_and_grad` so vocabulary logit scratch stays bounded at ``~0.19 GiB``.

    Args:
        model: Loaded Inkling-2-Mini model with frozen base weights and trainable decoder layers.
        tokens: Token array of shape ``(B, L)``.
        start: First supervised target index in ``tokens`` when using the default loss.
        end: Inclusive last supervised target index in ``tokens`` when using the default loss.
        loss_fn: Optional callable ``(model, hidden, tokens) -> scalar_loss`` or
            ``(scalar_loss, token_count)``.
        loss_chunk_size: Sequence tile size passed to :func:`projected_loss_and_grad` when
            ``loss_fn is None`` (``256`` by default; ``0`` processes the full span at once).

    Returns:
        Tuple ``((loss, token_count), adapter_grads_tree)``.
    """
    lm = model.model.language_model
    if lm.pipeline_size != 1 or lm.args.loop_config is None:
        raise ValueError("Expected an unsharded looped Inkling-2-Mini decoder")
    if tokens.ndim != 2 or tokens.shape[1] < 2:
        raise ValueError(f"Expected 2-D tokens array (B, L) with L >= 2, got shape {tokens.shape}")

    seq_len = tokens.shape[1]
    if end is None:
        end = seq_len - 1
    if not (0 < start <= end < seq_len):
        raise ValueError(f"Expected 0 < start <= end < {seq_len}, got start={start}, end={end}")
    if loss_chunk_size < 0:
        raise ValueError(f"loss_chunk_size must be >= 0, got {loss_chunk_size}")

    non_layer_trainable = [
        name
        for name, _ in tree_flatten(model.trainable_parameters())
        if not name.startswith("model.language_model.layers.")
    ]
    if non_layer_trainable:
        raise ValueError(
            "staged_grad only computes gradients for decoder layer parameters; "
            f"freeze non-layer parameters first: {non_layer_trainable}"
        )

    arrays = {}
    views = {}
    shapes = {}
    operations = []
    original_weights = [tree_flatten(layer.trainable_parameters()) for layer in lm.layers]
    gradients = {}
    adapters = {}

    def save_array(x):
        index = len(shapes)
        mx.eval(x)
        shapes[index] = (x.shape, x.dtype)
        arrays[index] = x
        return index

    def save_view(slice_ids, shape, dtype):
        index = len(shapes)
        shapes[index] = (shape, dtype)
        views[index] = slice_ids
        return index

    def materialize(i):
        if i in arrays:
            return arrays[i]
        slice_ids = views[i]
        if len(slice_ids) == 1:
            return arrays[slice_ids[0]]
        return mx.concatenate([arrays[s] for s in slice_ids], axis=0)

    def apply(fn, parents, weights=(), *, dedup_blocks=None):
        inputs = [materialize(i) for i in parents] + [x for _, x in weights]
        outputs = fn(*inputs)
        if dedup_blocks is None:
            ids = tuple(save_array(x) for x in outputs)
        else:
            prev_slices, is_boundary = dedup_blocks
            h_id = save_array(outputs[0])
            if len(outputs) == 1:
                ids = (h_id,)
            else:
                b_out = outputs[1]
                if is_boundary:
                    new_slice_id = save_array(b_out[-1:])
                    slice_ids = prev_slices + (new_slice_id,)
                else:
                    slice_ids = prev_slices
                b_id = save_view(slice_ids, b_out.shape, b_out.dtype)
                ids = (h_id, b_id)
        operations.append((fn, parents, weights, ids))
        return ids

    embedded = lm.embed(tokens[:, :-1])
    dtype = embedded.dtype
    initial = save_array(embedded)
    del embedded

    def run(first, last, h, blocks, bank=()):
        for offset, physical in enumerate(range(first, last)):
            layer = lm.layers[physical]
            if not original_weights[physical]:
                names, values = (), ()
            else:
                names, values = zip(*original_weights[physical], strict=True)
            weights = tuple(
                (f"model.language_model.layers.{physical}.{name}", x)
                for name, x in zip(names, values, strict=True)
            )
            visit = (
                mx.random.randint(0, 2**31 - 1, shape=(2,), dtype=mx.uint32)
                if model.training
                else None
            )
            if visit is not None:
                mx.eval(visit)
            parents = (h,) + (() if blocks is None else (blocks,)) + bank
            prev_slices = () if blocks is None else views[blocks]

            def forward(
                *args,
                layer=layer,
                names=names,
                visit=visit,
                has_blocks=blocks is not None,
                bank=bank,
                offset=offset,
                count=len(parents),
            ):
                if names:
                    layer.update(tree_unflatten(list(zip(names, args[count:], strict=True))))
                key = VISIT_KEY.set(visit)
                stage = STAGED.set(True)
                try:
                    states = args[1] if has_blocks else None
                    messages = (
                        lm.message_input(args[count - 2 : count], offset) if bank else None
                    )
                    h_new, b_new = layer(
                        args[0], states, cache=None, conv_mask=None, messages=messages
                    )
                    return (h_new,) if b_new is None else (h_new, b_new)
                finally:
                    STAGED.reset(stage)
                    VISIT_KEY.reset(key)

            result = apply(
                forward,
                parents,
                weights,
                dedup_blocks=(prev_slices, layer.is_block_boundary),
            )
            h, blocks = result[0], result[1] if len(result) > 1 else None
        return h, blocks

    core = lm.args.loop_core
    try:
        pre = run(0, core.start, initial, None)
        h, blocks = pre
        for repeat in range(lm.args.loop_config["num_passes"]):
            bank = ()
            if repeat:
                skip = shapes[pre[1]][0][0] + 1
                bank_slices = views[blocks][skip:]
                b_bank_id = save_view(
                    bank_slices,
                    (len(bank_slices), *shapes[blocks][0][1:]),
                    shapes[blocks][1],
                )
                (normed_id,) = apply(
                    lambda h_in: (unweighted_rms_norm(h_in.astype(mx.float32)),),
                    (h,),
                )
                # Track slicing dependency from blocks to b_bank_id via an identity op
                # so gradients flow back into blocks[skip:] in exact FP32 order.
                operations.append(
                    (
                        lambda b_in, s=skip: (b_in[s:],),
                        (blocks,),
                        (),
                        (b_bank_id,),
                    )
                )
                bank = (b_bank_id, normed_id)
                h, blocks = pre
            h, blocks = run(core.start, core.stop, h, blocks, bank)
        h, blocks = run(core.stop, len(lm.layers), h, blocks)

        def final_hidden(h_in, b_in):
            normed = unweighted_rms_norm(h_in.astype(mx.float32))
            return (lm.norm(lm.final_input(b_in, normed)[..., 0, :]).astype(dtype),)

        (hidden_id,) = apply(final_hidden, (h, blocks))
        hidden_arr = arrays.pop(hidden_id)
        if loss_fn is None:
            loss, token_count, dh_hidden = projected_loss_and_grad(
                model, hidden_arr, tokens, start, end, chunk_size=loss_chunk_size
            )
        else:
            count_box = {}

            def eval_loss(h_in):
                out = loss_fn(model, h_in, tokens)
                if isinstance(out, tuple):
                    val, count_box["count"] = out
                    return val
                return out

            (loss,), (dh_hidden,) = mx.vjp(
                eval_loss, [hidden_arr], [mx.array(1.0, dtype=mx.float32)]
            )
            token_count = count_box.get(
                "count", mx.array(tokens.shape[0] * (end - start + 1))
            )
        del hidden_arr
        mx.eval(loss, token_count, dh_hidden)
        gradients[hidden_id] = dh_hidden

        remaining_uses = {}
        for _, parents, _, _ in operations:
            for i in parents:
                for leaf in views.get(i, (i,)):
                    remaining_uses[leaf] = remaining_uses.get(leaf, 0) + 1

        for fn, parents, weights, outputs in reversed(operations):
            inputs = [materialize(i) for i in parents] + [x for _, x in weights]
            cot = [gradients.pop(i) if i in gradients else mx.zeros(*shapes[i]) for i in outputs]
            _, adj = mx.vjp(fn, inputs, cot)
            mx.eval(adj)
            for i, g in zip(parents, adj[: len(parents)], strict=True):
                gradients[i] = gradients[i] + g if i in gradients else g
            for (name, _), g in zip(weights, adj[len(parents) :], strict=True):
                adapters[name] = adapters[name] + g if name in adapters else g
            mx.eval(gradients, adapters)
            for i in outputs:
                arrays.pop(i, None)
            for i in parents:
                for leaf in views.get(i, (i,)):
                    remaining_uses[leaf] -= 1
                    if remaining_uses[leaf] == 0:
                        arrays.pop(leaf, None)
    finally:
        for index, layer in enumerate(lm.layers):
            if original_weights[index]:
                layer.update(tree_unflatten(original_weights[index]))
    return (loss, token_count), tree_unflatten(list(adapters.items()))
