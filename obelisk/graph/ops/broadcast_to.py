"""Op implementation for broadcast_to."""

from __future__ import annotations

from collections.abc import Iterable

from ..._native import NativeContext
from ..graph import Graph
from ..shape import ShapeLike
from ..type import TensorType
from ..value import StrongTensorValueLike, TensorValue


def broadcast_to(
    x: StrongTensorValueLike, shape: ShapeLike, dims: Iterable[int] | None = None
) -> TensorValue:
    """Repeats a tensor along new dimensions.

    By default the dimensions of ``x`` are the last ones of ``shape``. Pass ``dims`` to
    place them elsewhere. For example, this spreads one value per row over the row:

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        scale_type = TensorType(DType.float32, ["batch"], DeviceRef.GPU())
        with Graph("per_row", input_types=[scale_type]) as graph:
            y = ops.broadcast_to(graph.inputs[0], ["batch", 8], dims=[0])
            assert y.shape == ["batch", 8]
            graph.output(y)

    Args:
        x: The tensor to repeat.
        shape: The shape of the result.
        dims: For each dimension of ``x``, the dimension of the result it becomes. The
            two must have the same size, unless the one of ``x`` is 1, which is
            repeated.

    Returns:
        A tensor of shape ``shape``.

    Raises:
        GraphBuildError: If a dimension of ``x`` does not match the one it becomes.
    """
    x = TensorValue(x)
    target = TensorType(x.dtype, shape, x.device)
    if dims is None:
        if x.shape == target.shape:
            return x
        dims = range(max(target.rank - x.rank, 0), target.rank)
    graph = Graph.current
    type_handle = target._to_native(graph._native)
    return graph._add_op(
        "broadcast", NativeContext.add_broadcast, x, type_handle, list(dims)
    )
