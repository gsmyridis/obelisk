"""Op implementation for attention."""

from __future__ import annotations

import math

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def attention(
    q: StrongTensorValueLike,
    k_cache: StrongTensorValueLike,
    v_cache: StrongTensorValueLike,
    pos: StrongTensorValueLike,
    *,
    scale: float | None = None,
    sliding_window: int | None = None,
    sinks: StrongTensorValueLike | None = None,
) -> TensorValue:
    """Computes the attention of the new token of each sequence to the tokens in its cache.

    Each query attends to rows 0 to ``pos`` of the caches, or to the last
    ``sliding_window`` of them. If the caches hold fewer heads
    than there are query heads, consecutive query heads share one
    (`GQA <https://arxiv.org/abs/2305.13245>`_).

    The compiler puts the steps before it into the same kernel, so that a step costs no
    trip to memory. Today that kernel knows one sequence of steps, and compiling a graph
    with others is an error: the caches are results of :func:`cache_append`, queries and
    keys go through :func:`rope`, optionally after an :func:`rms_norm` to float32, and
    queries, keys and values are the parts of one tensor, in this order.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        def gpu(dtype, *shape):
            return TensorType(dtype, shape, DeviceRef.GPU())

        batch, max_seq_len, heads, kv_heads, head_dim = 4, 128, 4, 2, 64
        q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
        qkv = gpu(DType.bfloat16, batch, q_dim + 2 * kv_dim)
        cache = gpu(DType.bfloat16, batch, max_seq_len, kv_dim)
        table = gpu(DType.float32, max_seq_len, head_dim // 2)
        pos = gpu(DType.int32, batch)
        with Graph("attend", [qkv, cache, cache, table, table, pos]) as graph:
            qkv, k_cache, v_cache, cos, sin, pos = graph.inputs
            q, k, v = ops.split(qkv, [q_dim, kv_dim, kv_dim])
            q = ops.rope(ops.reshape(q, [batch, heads, head_dim]), cos, sin, pos)
            k = ops.rope(ops.reshape(k, [batch, kv_heads, head_dim]), cos, sin, pos)
            k_cache = ops.cache_append(k_cache, ops.reshape(k, [batch, kv_dim]), pos)
            v_cache = ops.cache_append(v_cache, v, pos)
            y = ops.attention(q, k_cache, v_cache, pos)
            assert y.shape == [batch, q_dim]
            graph.output(y)
        graph.compile()

    Args:
        q: The queries of the new tokens, of shape ``[batch, num_heads, head_dim]``.
        k_cache: The keys of all tokens including the new ones, with their heads side by
            side: ``[batch, max_seq_len, num_kv_heads * head_dim]``. A batch of 1 may
            leave out the first dimension.
        v_cache: The values of the same tokens, of the same type.
        pos: The position of each new token, counted from 0: an int32 tensor of shape
            ``[batch]``.
        scale: What to multiply the attention scores by before the softmax. Defaults to
            ``1 / sqrt(head_dim)``.
        sliding_window: How many tokens a query attends to at most, the new one included.
            Defaults to all of them. The caches still have a row for every position.
        sinks: One more score for each query head, of shape ``[num_heads]`` and with the
            dtype of ``q``. It takes part in the softmax as if there were a token whose
            value is zero, and ``scale`` does not apply to it.

    Returns:
        A tensor of shape ``[batch, num_heads * head_dim]`` with the dtype of ``q``.

    Raises:
        GraphBuildError: If the shapes or dtypes of the operands do not fit together.
    """
    q = TensorValue(q)
    graph = Graph.current
    return graph._add_op(
        "attention",
        graph._native.add_attention,
        q,
        *map(TensorValue, (k_cache, v_cache, pos)),
        None if sinks is None else TensorValue(sinks),
        1.0 / math.sqrt(int(q.shape[-1])) if scale is None else scale,
        sliding_window,
    )
