"""Op implementation for matmul."""

from __future__ import annotations

from ..._native import NativeContext
from ...dtype import DType
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def matmul(
    lhs: StrongTensorValueLike,
    rhs: StrongTensorValueLike,
    *,
    out_dtype: DType | None = None,
) -> TensorValue:
    """Computes the matrix product of two tensors. ``lhs @ rhs`` calls this.

    The last two dimensions of each operand are a matrix. The dimensions before them
    are batches, which broadcast:

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        a_type = TensorType(DType.bfloat16, ["batch", 1, 4, "k"], DeviceRef.GPU())
        b_type = TensorType(DType.bfloat16, [2, "k", 8], DeviceRef.GPU())
        with Graph("batched", input_types=[a_type, b_type]) as graph:
            y = ops.matmul(*graph.inputs, out_dtype=DType.float32)
            assert y.shape == ["batch", 2, 4, 8]
            graph.output(y)

    Args:
        lhs: The left operand, of shape ``[..., M, K]``.
        rhs: The right operand, of shape ``[..., K, N]``.
        out_dtype: The dtype of the result. Defaults to that of ``lhs``.

    Returns:
        A tensor of shape ``[..., M, N]``.

    Raises:
        GraphBuildError: If the operands' dtypes, devices or ``K`` differ.
    """
    return Graph.current._add_op(
        "matmul",
        NativeContext.add_matmul,
        TensorValue(lhs),
        TensorValue(rhs),
        None if out_dtype is None else DType(out_dtype).value,
    )
