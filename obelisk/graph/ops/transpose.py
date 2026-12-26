"""Op implementation for transpose."""

from __future__ import annotations

from collections.abc import Sequence

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def transpose(x: StrongTensorValueLike, perm: Sequence[int] = (1, 0)) -> TensorValue:
    """Reorders the dimensions of a tensor. ``x.T`` calls this for a matrix.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.float32, ["batch", 4, 8], DeviceRef.GPU())
        with Graph("reorder", input_types=[x_type]) as graph:
            y = ops.transpose(graph.inputs[0], (0, 2, 1))
            assert y.shape == ["batch", 8, 4]
            graph.output(y)

    Args:
        x: The tensor to transpose.
        perm: For each dimension of the result, the dimension of ``x`` it is. Defaults to
            swapping the two dimensions of a matrix.

    Returns:
        A tensor of the same dtype with the dimensions in the order of ``perm``.

    Raises:
        GraphBuildError: If ``perm`` does not name every dimension of ``x`` once.
    """
    graph = Graph.current
    return graph._add_op(
        "transpose", graph._native.add_transpose, TensorValue(x), list(perm)
    )
