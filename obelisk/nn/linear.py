"""Linear layers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .. import functional as F
from ..dtype import DType
from ..graph import Dim, DimLike
from ..tensor import Tensor
from .module import Module


class Linear(Module[[Tensor], Tensor]):
    """A linear projection ``x @ weight``, without a bias.

    The weight has shape ``[in_dim, out_dim]``. Checkpoints that store it as
    ``[out_dim, in_dim]``, as PyTorch does, must be transposed when they are loaded.

    .. code-block:: python

        from obelisk.nn import Linear

        layer = Linear(2048, 6144)
        assert layer.weight.shape == [2048, 6144]

    Args:
        in_dim: The size of the last dimension of the input.
        out_dim: The size of the last dimension of the result.
        out_dtype: The dtype of the result. Defaults to that of the input.
    """

    weight: Tensor
    """The projection matrix, of shape ``[in_dim, out_dim]``."""

    out_dtype: DType | None
    """The dtype of the result, or ``None`` for that of the input."""

    def __init__(
        self, in_dim: DimLike, out_dim: DimLike, *, out_dtype: DType | None = None
    ) -> None:
        self.weight = Tensor.declare([in_dim, out_dim])
        self.out_dtype = out_dtype

    @property
    def in_dim(self) -> Dim:
        """The size of the last dimension of the input."""
        return self.weight.shape[0]

    @property
    def out_dim(self) -> Dim:
        """The size of the last dimension of the result."""
        return self.weight.shape[1]

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the arguments of the constructor."""
        yield "in_dim", self.in_dim
        yield "out_dim", self.out_dim
        yield "out_dtype", self.out_dtype, None

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` projected to ``out_dim``."""
        return F.matmul(x, self.weight, out_dtype=self.out_dtype)
