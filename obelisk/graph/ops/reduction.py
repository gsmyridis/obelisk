"""Op implementations for reductions."""

from __future__ import annotations

from collections.abc import Sequence

from ..._native import NativeContext
from ...errors import GraphBuildError
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def sum(x: StrongTensorValueLike, axis: int | Sequence[int] = -1) -> TensorValue:
    """Sums a tensor along one or more dimensions, which the result does not have.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.float32, ["batch", 8], DeviceRef.GPU())
        with Graph("row_sums", input_types=[x_type]) as graph:
            y = ops.sum(graph.inputs[0])
            assert y.shape == ["batch"]
            graph.output(y)

    Args:
        x: The tensor to sum.
        axis: The dimension or dimensions to sum along. Negative ones count from the
            end. Defaults to the last one.

    Returns:
        A tensor of the same dtype with the remaining dimensions.

    Raises:
        GraphBuildError: If ``x`` has no dimension ``axis``.
    """
    x = TensorValue(x)
    axes = [axis] if isinstance(axis, int) else list(axis)
    for a in axes:
        if not -x.rank <= a < x.rank:
            raise GraphBuildError(
                f"axis {a} is out of range for a tensor of rank {x.rank}"
            )
    dims = sorted(a % x.rank for a in axes)
    return Graph.current._add_op("sum", NativeContext.add_reduce, "add", x, dims)
