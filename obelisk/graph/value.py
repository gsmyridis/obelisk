"""Symbolic values in a graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..dtype import DType
from ..errors import GraphBuildError
from .shape import Shape
from .type import DeviceRef, TensorType

if TYPE_CHECKING:
    from .graph import Graph


@runtime_checkable
class HasTensorValue(Protocol):
    """An object that stands for a value in the active graph."""

    def __tensorvalue__(self) -> TensorValue:
        """Returns that value."""
        ...


class TensorValue:
    """An input of a :class:`~obelisk.graph.Graph`, or the result of an operation in it.

    It holds no data. The compiler infers its type, so an operation that does not type
    check fails on the line that builds it.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType

        x_type = TensorType(DType.float32, ["batch", 8], DeviceRef.GPU())
        w_type = TensorType(DType.float32, [8, 4], DeviceRef.GPU())
        with Graph("project", input_types=[x_type, w_type]) as graph:
            x, w = graph.inputs
            y = x @ w
            assert y.shape == ["batch", 4]
            graph.output(y)

    Args:
        value: A value, or an object that stands for one. A number is not accepted,
            because it has no dtype: use :func:`obelisk.graph.ops.constant`.
    """

    __slots__ = ("_graph", "_handle", "_type")

    _graph: Graph
    _handle: int
    _type: TensorType

    def __init__(self, value: StrongTensorValueLike) -> None:
        if isinstance(value, HasTensorValue):
            value = value.__tensorvalue__()
        if not isinstance(value, TensorValue):
            raise TypeError(
                f"expected a tensor, got {type(value).__name__}; "
                "use ops.constant to turn a number into one"
            )
        self._graph = value._graph
        self._handle = value._handle
        self._type = value._type

    @classmethod
    def _from_handle(cls, graph: Graph, handle: int) -> TensorValue:
        """Wraps the value that the compiler calls ``handle``."""
        self = object.__new__(cls)
        self._graph = graph
        self._handle = handle
        self._type = TensorType._from_native(graph._native.read_value_type(handle))
        return self

    def _handle_in(self, graph: Graph) -> int:
        """Returns the handle, after checking that this value belongs to ``graph``."""
        if self._graph is not graph:
            raise GraphBuildError(
                f"{self!r} belongs to graph `{self._graph.name}`, "
                f"not to the active graph `{graph.name}`"
            )
        return self._handle

    @property
    def type(self) -> TensorType:
        """The type of this value."""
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
        """The device that holds this value."""
        return self._type.device

    @property
    def rank(self) -> int:
        """The number of dimensions."""
        return self._type.rank

    @property
    def T(self) -> TensorValue:
        """The transpose of a matrix. See :func:`obelisk.graph.ops.transpose`."""
        return ops.transpose(self)

    def cast(self, dtype: DType) -> TensorValue:
        """Converts every element to ``dtype``. See :func:`obelisk.graph.ops.cast`."""
        return ops.cast(self, dtype)

    def __add__(self, rhs: TensorValueLike) -> TensorValue:
        return ops.add(self, rhs)

    def __radd__(self, lhs: TensorValueLike) -> TensorValue:
        return ops.add(lhs, self)

    def __mul__(self, rhs: TensorValueLike) -> TensorValue:
        return ops.mul(self, rhs)

    def __rmul__(self, lhs: TensorValueLike) -> TensorValue:
        return ops.mul(lhs, self)

    def __matmul__(self, rhs: StrongTensorValueLike) -> TensorValue:
        return ops.matmul(self, rhs)

    def __repr__(self) -> str:
        return f"TensorValue({self._type})"


type StrongTensorValueLike = TensorValue | HasTensorValue
"""Anything that converts to a :class:`TensorValue` and knows its own dtype."""

type TensorValueLike = StrongTensorValueLike | int | float
"""Also allows a number, which takes the dtype of the other operand."""

# The operators need `ops`, which needs `TensorValue`.
from . import ops  # noqa: E402
