"""Op implementations for elementwise operations."""

from __future__ import annotations

from collections.abc import Callable

from ..._native import NativeContext
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue, TensorValueLike
from .broadcast_to import broadcast_to
from .constant import constant


def _promote(
    lhs: TensorValueLike, rhs: TensorValueLike
) -> tuple[TensorValue, TensorValue]:
    """Gives both operands the shape of the one with more dimensions."""
    if isinstance(rhs, (int, float)):
        # `TensorValue` rejects `lhs` if it is a number too: neither has a dtype then.
        lhs = TensorValue(lhs)  # type: ignore[arg-type]
        rhs = constant(rhs, lhs.dtype, lhs.device)
    elif isinstance(lhs, (int, float)):
        rhs = TensorValue(rhs)
        lhs = constant(lhs, rhs.dtype, rhs.device)
    lhs, rhs = TensorValue(lhs), TensorValue(rhs)
    if lhs.rank < rhs.rank:
        lhs = broadcast_to(lhs, rhs.shape)
    elif rhs.rank < lhs.rank:
        rhs = broadcast_to(rhs, lhs.shape)
    return lhs, rhs


def _elementwise_binary(
    name: str,
) -> Callable[[TensorValueLike, TensorValueLike], TensorValue]:
    def elementwise_op(lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
        lhs, rhs = _promote(lhs, rhs)
        return Graph.current._add_op(name, NativeContext.add_binary, name, lhs, rhs)

    elementwise_op.__name__ = elementwise_op.__qualname__ = name
    return elementwise_op


def _elementwise_unary(name: str) -> Callable[[StrongTensorValueLike], TensorValue]:
    def elementwise_op(x: StrongTensorValueLike) -> TensorValue:
        x = TensorValue(x)
        return Graph.current._add_op(name, NativeContext.add_unary, name, x)

    elementwise_op.__name__ = elementwise_op.__qualname__ = name
    return elementwise_op


add = _elementwise_binary("add")
add.__doc__ = """Adds two tensors element by element. ``lhs + rhs`` calls this.

.. code-block:: python

    from obelisk.dtype import DType
    from obelisk.graph import DeviceRef, Graph, TensorType, ops

    x_type = TensorType(DType.float32, ["batch", 8], DeviceRef.GPU())
    bias_type = TensorType(DType.float32, [8], DeviceRef.GPU())
    with Graph("add_bias", input_types=[x_type, bias_type]) as graph:
        x, bias = graph.inputs
        y = ops.add(x, bias)
        assert y.shape == ["batch", 8]
        graph.output(y)

Args:
    lhs: The left operand.
    rhs: The right operand. Either operand may be a number, which takes the dtype of the
        other, or have fewer dimensions, in which case it is repeated along the missing
        leading ones.

Returns:
    A tensor with the shape of the operand that has more dimensions.

Raises:
    GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
"""

mul = _elementwise_binary("mul")
mul.__doc__ = """Multiplies two tensors element by element. ``lhs * rhs`` calls this.

Args:
    lhs: The left operand.
    rhs: The right operand. Numbers and missing dimensions work as in :func:`add`.

Returns:
    A tensor with the shape of the operand that has more dimensions.

Raises:
    GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
"""

relu = _elementwise_unary("relu")
relu.__doc__ = """Computes the rectified linear unit, ``max(x, 0)``, of each element.

Args:
    x: The input.

Returns:
    A tensor of the same type as ``x``.
"""

rsqrt = _elementwise_unary("rsqrt")
rsqrt.__doc__ = """Computes the reciprocal square root of each element.

Args:
    x: The input.

Returns:
    A tensor of the same type as ``x``.
"""

silu = _elementwise_unary("silu")
silu.__doc__ = """Computes the sigmoid linear unit, ``x * sigmoid(x)``, of each element.

It is also called Swish.

Args:
    x: The input.

Returns:
    A tensor of the same type as ``x``.
"""
