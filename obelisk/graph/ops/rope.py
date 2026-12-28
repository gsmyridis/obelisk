"""Op implementation for rope."""

from __future__ import annotations

from ...dtype import DType
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def rope(
    x: StrongTensorValueLike,
    cos: StrongTensorValueLike,
    sin: StrongTensorValueLike,
    pos: StrongTensorValueLike,
    *,
    out_dtype: DType | None = None,
) -> TensorValue:
    """Rotates queries or keys by the position of their token.

    `RoPE <https://arxiv.org/abs/2104.09864>`_ takes elements ``i`` and ``i + head_dim / 2``
    of a head as a point in the plane, and rotates it by an angle that is proportional to
    the position. The result is computed in float32 and rounded once.

    So far it can only be compiled for the new token of :func:`attention`.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        gpu = DeviceRef.GPU()
        heads = TensorType(DType.bfloat16, ["batch", 8, 64], gpu)
        table = TensorType(DType.float32, [128, 32], gpu)
        pos = TensorType(DType.int32, ["batch"], gpu)
        with Graph("rotate", input_types=[heads, table, table, pos]) as graph:
            y = ops.rope(*graph.inputs)
            assert y.type == heads
            graph.output(y)

    Args:
        x: The heads, of shape ``[batch, ..., head_dim]``.
        cos: The cosine of each position's rotation angles, a float32 tensor of shape
            ``[max_seq_len, head_dim // 2]``. :func:`obelisk.nn.rope_tables` computes it.
        sin: The sine of the same angles.
        pos: The position of each token, counted from 0: an int32 tensor of shape
            ``[batch]``.
        out_dtype: The dtype of the result. Defaults to that of ``x``.

    Returns:
        A tensor with the shape of ``x``.

    Raises:
        GraphBuildError: If the shapes or dtypes of the operands do not fit together.
    """
    x = TensorValue(x)
    graph = Graph.current
    return graph._add_op(
        "rope",
        graph._native.add_rope,
        x,
        *map(TensorValue, (cos, sin, pos)),
        (x.dtype if out_dtype is None else DType(out_dtype)).value,
    )
