"""Modules that hold a list of modules."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import Any

from ..tensor import Tensor
from .module import Module


class ModuleList[M: Module[..., Any]](list[M], Module[[Tensor], Tensor]):
    """A list of modules that is itself a module.

    Its children are named by their index:

    .. code-block:: python

        from obelisk.nn import Linear, ModuleList

        layers = ModuleList([Linear(5, 10), Linear(10, 5)])
        assert [name for name, _ in layers.parameters] == ["0.weight", "1.weight"]
    """

    def _attributes(self) -> Iterable[tuple[str, Any]]:
        yield from ((str(i), module) for i, module in enumerate(self))
        yield from super()._attributes()

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the modules without their names."""
        yield from self

    # `list` comes first in the method resolution order.
    __repr__ = Module.__repr__


class Sequential[M: Module[[Tensor], Tensor]](ModuleList[M]):
    """Applies modules one after another.

    .. code-block:: python

        from obelisk.nn import Linear, ReLU, Sequential

        mlp = Sequential(Linear(1024, 4096), ReLU(), Linear(4096, 1024))

    Args:
        *modules: The modules, in the order they are applied. Each takes one tensor and
            returns one.
    """

    def __init__(self, *modules: M) -> None:
        super().__init__(modules)

    def forward(self, x: Tensor) -> Tensor:
        """Returns the result of the last module."""
        return functools.reduce(lambda x, module: module(x), self, x)
