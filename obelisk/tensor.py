"""The tensor type that modules are written against.

The compiler generates source for another program to run, so a :class:`Tensor` never
holds data. It is one of two things:

- A *parameter*: a declaration of a weight that the generated program will be given.
  Modules create these in ``__init__`` with :meth:`Tensor.declare`.
- A *value*: the result of an operation in a graph that is being built. Operations in
  :mod:`obelisk.functional` return these.

Both have the same interface, so ``forward`` can use ``self.weight`` and its arguments
alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar
from types import MappingProxyType

from ._context import contextvar_context
from .dtype import DType
from .errors import GraphBuildError
from .graph import (
    DeviceRef,
    Graph,
    Shape,
    ShapeLike,
    StrongTensorValueLike,
    TensorType,
    TensorValue,
    TensorValueLike,
)

__all__ = ["Tensor", "default_device", "default_dtype", "defaults"]

_DEFAULT_DTYPE: ContextVar[DType] = ContextVar("_DEFAULT_DTYPE", default=DType.bfloat16)
_DEFAULT_DEVICE: ContextVar[DeviceRef] = ContextVar(
    "_DEFAULT_DEVICE", default=DeviceRef.GPU()
)
_BOUND_PARAMETERS: ContextVar[Mapping[Tensor, TensorValue]] = ContextVar(
    "_BOUND_PARAMETERS", default=MappingProxyType({})
)


def defaults(
    dtype: DType | None = None, device: DeviceRef | None = None
) -> tuple[DType, DeviceRef]:
    """Fills in the default for each argument that is ``None``.

    Args:
        dtype: A dtype, or ``None`` for the one that :func:`default_dtype` sets. That
            is bfloat16 if nothing sets it.
        device: A device, or ``None`` for the one that :func:`default_device` sets.
            That is GPU 0 if nothing sets it.

    Returns:
        The dtype and the device.
    """
    return (
        _DEFAULT_DTYPE.get() if dtype is None else dtype,
        _DEFAULT_DEVICE.get() if device is None else device,
    )


def default_dtype(dtype: DType) -> AbstractContextManager[DType]:
    """Sets the dtype of tensors that are created in a block without one.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.nn import Linear
        from obelisk.tensor import default_dtype

        with default_dtype(DType.float16):
            layer = Linear(4096, 4096)
        assert layer.weight.dtype == DType.float16

    Args:
        dtype: The default inside the block.

    Returns:
        A context manager that restores the previous default when it exits.
    """
    return contextvar_context(_DEFAULT_DTYPE, DType(dtype))


def default_device(device: DeviceRef) -> AbstractContextManager[DeviceRef]:
    """Sets the device of tensors that are created in a block without one.

    Args:
        device: The default inside the block.

    Returns:
        A context manager that restores the previous default when it exits.
    """
    return contextvar_context(_DEFAULT_DEVICE, device)


def bind_parameters(
    values: Mapping[Tensor, TensorValue],
) -> AbstractContextManager[Mapping[Tensor, TensorValue]]:
    """Makes each parameter in ``values`` stand for a graph value inside a block."""
    return contextvar_context(_BOUND_PARAMETERS, values)


class Tensor:
    """A parameter of a module, or a value in a graph.

    Create a parameter with :meth:`declare`. Its value is supplied to the generated
    program, so there is nothing to initialize:

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.tensor import Tensor

        weight = Tensor.declare([2048], dtype=DType.float32)
        assert weight.shape == [2048]

    Tensors are compared and hashed by identity. Two modules that hold the same tensor
    share that weight.
    """

    __slots__ = ("_type", "_value")

    _type: TensorType
    _value: TensorValue | None

    def __init__(self, type: TensorType, value: TensorValue | None = None) -> None:
        self._type = type
        self._value = value

    @classmethod
    def declare(
        cls,
        shape: ShapeLike,
        dtype: DType | None = None,
        device: DeviceRef | None = None,
    ) -> Tensor:
        """Declares a parameter.

        Args:
            shape: The shape of the parameter.
            dtype: The dtype. Defaults to the one that :func:`default_dtype` sets.
            device: The device. Defaults to the one that :func:`default_device` sets.

        Returns:
            A tensor that can be used in ``forward`` while the module that holds it is
            traced.
        """
        dtype, device = defaults(dtype, device)
        return cls(TensorType(dtype, shape, device))

    @classmethod
    def from_graph_value(cls, value: StrongTensorValueLike) -> Tensor:
        """Wraps a value of a graph.

        Args:
            value: The value to wrap.

        Returns:
            A tensor that stands for ``value``.
        """
        value = TensorValue(value)
        return cls(value.type, value)

    def __tensorvalue__(self) -> TensorValue:
        """Returns the value that this tensor stands for in the active graph.

        Raises:
            GraphBuildError: If it is a parameter that the active graph does not have.
        """
        if self._value is not None:
            return self._value
        value = _BOUND_PARAMETERS.get().get(self)
        if value is None:
            raise GraphBuildError(
                f"parameter {self!r} is not bound in graph `{Graph.current.name}`. "
                "Trace the module that holds it with `Module.trace`, and hold a list of "
                "modules in a `ModuleList`, because a plain list is not searched."
            )
        return value

    @property
    def type(self) -> TensorType:
        """The type of the tensor."""
        return self._type

    @property
    def shape(self) -> Shape:
        """The dimensions, outermost first."""
        return self._type.shape

    @property
    def dtype(self) -> DType:
        """The element type."""
        return self._type.dtype

    @property
    def device(self) -> DeviceRef:
        """The device that holds the tensor."""
        return self._type.device

    @property
    def rank(self) -> int:
        """The number of dimensions."""
        return self._type.rank

    @property
    def T(self) -> Tensor:
        """The transpose of a matrix. See :func:`obelisk.functional.transpose`."""
        return F.transpose(self)

    def cast(self, dtype: DType) -> Tensor:
        """Converts every element to ``dtype``. See :func:`obelisk.functional.cast`."""
        return F.cast(self, dtype)

    def __add__(self, rhs: TensorValueLike) -> Tensor:
        return F.add(self, rhs)

    def __radd__(self, lhs: TensorValueLike) -> Tensor:
        return F.add(lhs, self)

    def __mul__(self, rhs: TensorValueLike) -> Tensor:
        return F.mul(self, rhs)

    def __rmul__(self, lhs: TensorValueLike) -> Tensor:
        return F.mul(lhs, self)

    def __matmul__(self, rhs: StrongTensorValueLike) -> Tensor:
        return F.matmul(self, rhs)

    def __repr__(self) -> str:
        return f"Tensor({self._type})"


# The operators need `functional`, which needs `Tensor`.
from . import functional as F  # noqa: E402
