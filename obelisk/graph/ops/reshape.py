"""Op implementation for reshape."""

from __future__ import annotations

from ..graph import Graph
from ..shape import ShapeLike
from ..type import TensorType
from ..value import StrongTensorValueLike, TensorValue


def reshape(x: StrongTensorValueLike, shape: ShapeLike) -> TensorValue:
    """Gives a tensor another shape. The elements keep their order.

    It moves nothing, but no kernel computes what is on both sides of it. For GPUs of NVIDIA it can
    so far only be compiled where it separates or joins the heads of :func:`attention`.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.bfloat16, ["batch", 512], DeviceRef.GPU())
        with Graph("heads", input_types=[x_type]) as graph:
            y = ops.reshape(graph.inputs[0], ["batch", 8, 64])
            assert y.shape == ["batch", 8, 64]
            graph.output(y)

    Args:
        x: The tensor to reshape.
        shape: The shape of the result. Every symbolic dimension of ``x`` appears in it,
            and the static ones have the same product.

    Returns:
        A tensor of shape ``shape`` with the dtype of ``x``.

    Raises:
        GraphBuildError: If the number of elements may differ.
    """
    x = TensorValue(x)
    graph = Graph.current
    target = TensorType(x.dtype, shape, x.device)._to_native(graph._native)
    return graph._add_op("reshape", graph._native.add_reshape, x, target)
