"""Op implementation for split."""

from __future__ import annotations

from collections.abc import Sequence

from ...errors import GraphBuildError
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def split(
    x: StrongTensorValueLike, split_sizes: Sequence[int], axis: int = -1
) -> list[TensorValue]:
    """Cuts a tensor into consecutive parts along one dimension.

    So far the parts can only be compiled as the queries, keys and values of
    :func:`attention`.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.bfloat16, ["batch", 10], DeviceRef.GPU())
        with Graph("parts", input_types=[x_type]) as graph:
            left, right = ops.split(graph.inputs[0], [4, 6])
            assert left.shape == ["batch", 4]
            assert right.shape == ["batch", 6]
            graph.output(left, right)

    Args:
        x: The tensor to cut.
        split_sizes: The size of each part. They add up to the size of the dimension.
        axis: The dimension to cut, which must be static. Negative ones count from the
            end. Defaults to the last one.

    Returns:
        The parts, in order.

    Raises:
        GraphBuildError: If ``x`` has no static dimension ``axis``, or the sizes do not
            add up to it.
    """
    x = TensorValue(x)
    if not -x.rank <= axis < x.rank:
        raise GraphBuildError(
            f"axis {axis} is out of range for a tensor of rank {x.rank}"
        )
    axis %= x.rank
    if x.shape[axis] != sum(split_sizes):
        raise GraphBuildError(
            f"parts of sizes {list(split_sizes)} do not add up to dimension {axis} "
            f"of {x.type}"
        )
    graph = Graph.current
    parts = []
    start = 0
    for size in split_sizes:
        parts.append(
            graph._add_op("split", graph._native.add_slice, x, axis, start, size)
        )
        start += size
    return parts
