"""Op implementation for vecmat."""

from __future__ import annotations

from ...dtype import DType
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def vecmat(
    lhs: StrongTensorValueLike,
    rhs: StrongTensorValueLike,
    *,
    out_dtype: DType | None = None,
) -> TensorValue:
    """Multiplies each vector of ``lhs`` by a matrix of its own.

    With :func:`matmul`, all rows of a batch share one matrix. Here each row can have
    another one, such as the weight of the expert that it was routed to:

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.bfloat16, ["batch", 64], DeviceRef.GPU())
        weight_type = TensorType(DType.bfloat16, [32, 64, 128], DeviceRef.GPU())
        expert_type = TensorType(DType.int32, ["batch"], DeviceRef.GPU())
        with Graph("moe", input_types=[x_type, weight_type, expert_type]) as graph:
            x, weight, expert = graph.inputs
            y = ops.vecmat(x, ops.take(weight, expert))
            assert y.shape == ["batch", 128]
            graph.output(y)

    Args:
        lhs: The vectors, of shape ``[..., K]``.
        rhs: The matrices, of shape ``[..., K, N]``, with the same leading dimensions.
        out_dtype: The dtype of the result. Defaults to that of ``lhs``.

    Returns:
        A tensor of shape ``[..., N]``.

    Raises:
        GraphBuildError: If the shapes do not match, or the devices differ.
    """
    graph = Graph.current
    return graph._add_op(
        "vecmat",
        graph._native.add_vecmat,
        TensorValue(lhs),
        TensorValue(rhs),
        None if out_dtype is None else DType(out_dtype).value,
    )
