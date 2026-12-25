"""Activation functions as modules, for use in :class:`~obelisk.nn.Sequential`.

Inside ``forward``, call the function in :mod:`obelisk.functional` instead.
"""

from __future__ import annotations

from .. import functional as F
from ..tensor import Tensor
from .module import Module


class ReLU(Module[[Tensor], Tensor]):
    """Applies :func:`obelisk.functional.relu`."""

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``max(x, 0)`` for each element."""
        return F.relu(x)


class SiLU(Module[[Tensor], Tensor]):
    """Applies :func:`obelisk.functional.silu`."""

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x * sigmoid(x)`` for each element."""
        return F.silu(x)
