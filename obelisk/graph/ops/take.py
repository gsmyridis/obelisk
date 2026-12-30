"""Op implementation for take."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def take(x: StrongTensorValueLike, indices: StrongTensorValueLike) -> TensorValue:
    """Selects slices along the first dimension, like ``x[indices]`` in NumPy.

    Nothing is copied: the operation that uses the result reads ``x`` at the selected
    positions. To copy rows of a table, use :func:`gather`.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        bias_type = TensorType(DType.bfloat16, [32, 256], DeviceRef.GPU())
        indices_type = TensorType(DType.int32, ["batch", 4], DeviceRef.GPU())
        x_type = TensorType(DType.bfloat16, ["batch", 4, 256], DeviceRef.GPU())
        with Graph("biases", input_types=[bias_type, indices_type, x_type]) as graph:
            bias, indices, x = graph.inputs
            selected = ops.take(bias, indices)
            assert selected.shape == ["batch", 4, 256]
            graph.output(x + selected)

    Args:
        x: The tensor to select from, of shape ``[count, ...]``.
        indices: Positions along the first dimension of ``x``, in 32-bit or 64-bit
            integers. They are not checked: one outside of ``x`` reads other memory.

    Returns:
        A tensor with the dimensions of ``indices``, then those of ``x`` without its
        first.

    Raises:
        GraphBuildError: If ``x`` has no dimension, or ``indices`` the wrong dtype.
    """
    graph = Graph.current
    return graph._add_op(
        "take", graph._native.add_take, TensorValue(x), TensorValue(indices)
    )
