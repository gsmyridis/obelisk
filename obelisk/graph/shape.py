"""Tensor shapes."""

from __future__ import annotations

from collections.abc import Iterable

from .dim import Dim, DimLike


class Shape(tuple[Dim, ...]):
    """The dimensions of a tensor, outermost first.

    A shape compares equal to any list or tuple of the same dimensions:

    .. code-block:: python

        from obelisk.graph import Shape

        assert Shape(["batch", 4096]) == ["batch", 4096]
    """

    def __new__(cls, dims: ShapeLike = ()) -> Shape:
        """Converts each of ``dims`` to a :class:`Dim`."""
        return super().__new__(cls, (Dim(dim) for dim in dims))

    @property
    def rank(self) -> int:
        """The number of dimensions."""
        return len(self)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, (list, tuple)) and tuple(self) == tuple(other)

    # `tuple` defines its own `__ne__`, which would not follow `__eq__`.
    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = tuple.__hash__


type ShapeLike = Iterable[DimLike]
"""Anything that converts to a :class:`Shape`."""
