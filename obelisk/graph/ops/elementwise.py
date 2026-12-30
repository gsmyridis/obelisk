"""Op implementations for elementwise operations."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue, TensorValueLike
from .broadcast_to import broadcast_to
from .constant import constant


def add(lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
    """Adds two tensors element by element. ``lhs + rhs`` calls this.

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
        rhs: The right operand. Either operand may be a number, which takes the dtype of
            the other, or have fewer dimensions, in which case it is repeated along the
            missing leading ones.

    Returns:
        A tensor with the shape of the operand that has more dimensions.

    Raises:
        GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
    """
    return _add_binary("add", lhs, rhs)


def mul(lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
    """Multiplies two tensors element by element. ``lhs * rhs`` calls this.

    Args:
        lhs: The left operand.
        rhs: The right operand. Numbers and missing dimensions work as in :func:`add`.

    Returns:
        A tensor with the shape of the operand that has more dimensions.

    Raises:
        GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
    """
    return _add_binary("mul", lhs, rhs)


def max(lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
    """Takes the larger element of two tensors, element by element.

    Args:
        lhs: The left operand.
        rhs: The right operand. Numbers and missing dimensions work as in :func:`add`.

    Returns:
        A tensor with the shape of the operand that has more dimensions.

    Raises:
        GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
    """
    return _add_binary("max", lhs, rhs)


def min(lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
    """Takes the smaller element of two tensors, element by element.

    Args:
        lhs: The left operand.
        rhs: The right operand. Numbers and missing dimensions work as in :func:`add`.

    Returns:
        A tensor with the shape of the operand that has more dimensions.

    Raises:
        GraphBuildError: If the dtypes, the devices or the aligned dimensions differ.
    """
    return _add_binary("min", lhs, rhs)


def relu(x: StrongTensorValueLike) -> TensorValue:
    """Computes the rectified linear unit, ``max(x, 0)``, of each element.

    Args:
        x: The input.

    Returns:
        A tensor of the same type as ``x``.
    """
    return _add_unary("relu", x)


def rsqrt(x: StrongTensorValueLike) -> TensorValue:
    """Computes the reciprocal square root, ``1 / sqrt(x)``, of each element.

    Args:
        x: The input.

    Returns:
        A tensor of the same type as ``x``.
    """
    return _add_unary("rsqrt", x)


def sigmoid(x: StrongTensorValueLike) -> TensorValue:
    """Computes the logistic function, ``1 / (1 + exp(-x))``, of each element.

    Args:
        x: The input.

    Returns:
        A tensor of the same type as ``x``.
    """
    return _add_unary("sigmoid", x)


def silu(x: StrongTensorValueLike) -> TensorValue:
    """Computes the sigmoid linear unit, ``x * sigmoid(x)``, of each element.

    It is also called Swish.

    Args:
        x: The input.

    Returns:
        A tensor of the same type as ``x``.
    """
    return _add_unary("silu", x)


def _add_unary(kind: str, x: StrongTensorValueLike) -> TensorValue:
    graph = Graph.current
    return graph._add_op(kind, graph._native.add_unary, kind, TensorValue(x))


def _add_binary(kind: str, lhs: TensorValueLike, rhs: TensorValueLike) -> TensorValue:
    lhs, rhs = _promote(lhs, rhs)
    graph = Graph.current
    return graph._add_op(kind, graph._native.add_binary, kind, lhs, rhs)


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
