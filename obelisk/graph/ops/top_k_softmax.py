"""Op implementation for top_k_softmax."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def top_k_softmax(x: StrongTensorValueLike, k: int) -> tuple[TensorValue, TensorValue]:
    """Finds the ``k`` largest elements of each row, and the softmax over only those.

    A mixture of experts uses it to select the experts of each token:

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        logits_type = TensorType(DType.bfloat16, ["batch", 32], DeviceRef.GPU())
        with Graph("router", input_types=[logits_type]) as graph:
            weights, experts = ops.top_k_softmax(graph.inputs[0], 4)
            assert weights.shape == ["batch", 4]
            assert experts.dtype == DType.int32
            graph.output(weights, experts)

    Args:
        x: A floating-point tensor of shape ``[rows, cols]``, with static ``cols``.
        k: How many elements to select, at most ``cols``.

    Returns:
        The softmax in float32 and the columns in int32, both of shape ``[rows, k]``.
        The largest element comes first, and of equal ones the first column.

    Raises:
        GraphBuildError: If ``x`` is not such a tensor or has fewer than ``k`` columns.
    """
    graph = Graph.current
    return graph._add_op_with_two_results(
        "top_k_softmax", graph._native.add_top_k_softmax, TensorValue(x), k
    )
