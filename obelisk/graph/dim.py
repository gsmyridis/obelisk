"""Dimensions of tensor shapes."""

from __future__ import annotations

from dataclasses import dataclass


class Dim:
    """One dimension of a tensor's shape.

    ``Dim(value)`` picks the kind of dimension from the type of ``value``. Most code
    never calls it, because every function that takes a shape converts its entries:

    .. code-block:: python

        from obelisk.graph import Dim, StaticDim, SymbolicDim

        assert isinstance(Dim(4096), StaticDim)
        assert isinstance(Dim("batch"), SymbolicDim)

    A dimension equals the int or string it was made from.
    """

    def __new__(cls, value: DimLike) -> Dim:
        """Creates a dimension of the kind that fits ``value``."""
        if cls is not Dim:
            return super().__new__(cls)
        if isinstance(value, Dim):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return object.__new__(StaticDim)
        if isinstance(value, str):
            return object.__new__(SymbolicDim)
        raise TypeError(
            f"a dimension is an int or a str, got {value!r} ({type(value).__name__})"
        )

    # Python calls this on whatever `__new__` returns; the subclasses override it.
    def __init__(self, value: DimLike) -> None:
        del value

    def __int__(self) -> int:
        """Returns the size, which only a :class:`StaticDim` has."""
        raise TypeError(f"int({self!r}): only a static dimension has a known size")


@dataclass(frozen=True, eq=False, repr=False)
class StaticDim(Dim):
    """A dimension whose size is known when the graph is built."""

    dim: int
    """The size of the dimension."""

    def __init__(self, dim: int | StaticDim) -> None:
        if isinstance(dim, bool) or not isinstance(dim, (int, StaticDim)):
            raise TypeError(f"StaticDim takes an int, got {type(dim).__name__}")
        if int(dim) < 0:
            raise ValueError(f"a dimension cannot be negative, got {dim}")
        object.__setattr__(self, "dim", int(dim))

    def __int__(self) -> int:
        return self.dim

    def __eq__(self, other: object) -> bool:
        if isinstance(other, StaticDim):
            return self.dim == other.dim
        return not isinstance(other, bool) and self.dim == other

    def __hash__(self) -> int:
        return hash(self.dim)

    def __str__(self) -> str:
        return str(self.dim)

    def __repr__(self) -> str:
        return f"Dim({self.dim})"


@dataclass(frozen=True, eq=False, repr=False)
class SymbolicDim(Dim):
    """A dimension whose size is only known at run time, identified by name.

    Two dimensions with the same name have the same size. Every name that a graph
    uses must appear in the type of one of its inputs.
    """

    name: str
    """The name of the dimension."""

    def __init__(self, name: str | SymbolicDim) -> None:
        if isinstance(name, SymbolicDim):
            name = name.name
        if not isinstance(name, str):
            raise TypeError(f"SymbolicDim takes a str, got {type(name).__name__}")
        if not name:
            raise ValueError("a symbolic dimension needs a name")
        object.__setattr__(self, "name", name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SymbolicDim):
            return self.name == other.name
        return self.name == other

    def __hash__(self) -> int:
        return hash(self.name)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Dim({self.name!r})"


type DimLike = int | str | Dim
"""Anything that converts to a :class:`Dim`."""
