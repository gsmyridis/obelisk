"""Op implementation for argmax."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def argmax(x: StrongTensorValueLike) -> TensorValue:
    """Finds the largest element of each row.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        logits_type = TensorType(DType.bfloat16, [4, 1024], DeviceRef.GPU())
        with Graph("greedy", input_types=[logits_type]) as graph:
            token_ids = ops.argmax(graph.inputs[0])
            assert token_ids.type == TensorType(DType.int32, [4], DeviceRef.GPU())
            graph.output(token_ids)

    Args:
        x: A floating-point tensor of shape ``[rows, cols]``.

    Returns:
        The column of each row's largest element, as an int32 tensor of shape ``[rows]``.

    Raises:
        GraphBuildError: If ``x`` is not a floating-point tensor of rank 2.
    """
    graph = Graph.current
    return graph._add_op("argmax", graph._native.add_argmax, TensorValue(x))
