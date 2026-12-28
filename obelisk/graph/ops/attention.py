"""Op implementation for attention."""

from __future__ import annotations

import math

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def attention(
    qkv: StrongTensorValueLike,
    k_cache: StrongTensorValueLike,
    v_cache: StrongTensorValueLike,
    cos: StrongTensorValueLike,
    sin: StrongTensorValueLike,
    pos: StrongTensorValueLike,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    rms_norm_eps: float = 1e-6,
    q_norm: StrongTensorValueLike | None = None,
    k_norm: StrongTensorValueLike | None = None,
) -> TensorValue:
    """Computes one decode step of grouped-query attention.

    For each sequence it rotates the query and the key of the new token by its position
    (`RoPE <https://arxiv.org/abs/2104.09864>`_), writes the key and the value to row
    ``pos`` of the caches, and attends to rows 0 to ``pos``. Each key and value head
    serves ``num_heads / num_kv_heads`` query heads
    (`GQA <https://arxiv.org/abs/2305.13245>`_).

    The caches are updated in place. So each must be an input of the graph that no other
    operation uses, which is checked when the graph is verified.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        def gpu(dtype, *shape):
            return TensorType(dtype, shape, DeviceRef.GPU())

        batch, max_seq_len, heads, kv_heads, head_dim = 4, 128, 4, 2, 64
        qkv = gpu(DType.bfloat16, batch, (heads + 2 * kv_heads) * head_dim)
        cache = gpu(DType.bfloat16, batch, max_seq_len, kv_heads * head_dim)
        table = gpu(DType.float32, max_seq_len, head_dim // 2)
        pos = gpu(DType.int32, batch)
        with Graph("attend", [qkv, cache, cache, table, table, pos]) as graph:
            y = ops.attention(
                *graph.inputs, num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim
            )
            assert y.shape == [batch, heads * head_dim]
            graph.output(y)

    Args:
        qkv: The queries, keys and values of the new token of each sequence, packed in
            that order: ``[batch, (num_heads + 2 * num_kv_heads) * head_dim]``.
        k_cache: The keys of the tokens so far, after rotation:
            ``[batch, max_seq_len, num_kv_heads * head_dim]``. A batch of 1 may leave out
            the first dimension.
        v_cache: The values of the tokens so far, of the same type.
        cos: The cosine of each position's rotation angles, a float32 tensor of shape
            ``[max_seq_len, head_dim // 2]``. :func:`obelisk.nn.rope_tables` computes it.
        sin: The sine of the same angles.
        pos: The position of each new token, counted from 0: an int32 tensor of shape
            ``[batch]``.
        num_heads: The number of query heads.
        num_kv_heads: The number of key and value heads. It divides ``num_heads``.
        head_dim: The size of one head. It is even.
        scale: What to multiply the attention scores by before the softmax. Defaults to
            ``1 / sqrt(head_dim)``.
        rms_norm_eps: The epsilon of the RMS normalization that ``q_norm`` and ``k_norm``
            turn on.
        q_norm: If given, each query head is RMS-normalized before its rotation and then
            multiplied by this weight, of shape ``[head_dim]``.
        k_norm: The same for the key heads. Pass both or neither.

    Returns:
        A tensor of shape ``[batch, num_heads * head_dim]`` with the dtype of ``qkv``.

    Raises:
        GraphBuildError: If the shapes or dtypes of the operands do not fit together, or
            only one of ``q_norm`` and ``k_norm`` is given.
    """
    graph = Graph.current
    return graph._add_op(
        "attention",
        graph._native.add_attention,
        *map(TensorValue, (qkv, k_cache, v_cache, cos, sin, pos)),
        num_heads,
        num_kv_heads,
        head_dim,
        1.0 / math.sqrt(head_dim) if scale is None else scale,
        rms_norm_eps,
        None if q_norm is None else TensorValue(q_norm),
        None if k_norm is None else TensorValue(k_norm),
    )
