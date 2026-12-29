"""Linear layers of which each row uses another one."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .. import functional as F
from ..dtype import DType
from ..graph import DimLike
from ..tensor import Tensor
from .module import Module


class ExpertLinear(Module[[Tensor, Tensor], Tensor]):
    """One linear projection with a bias per expert: ``x @ weight[e] + bias[e]``.

    Each row of the input says which expert ``e`` it goes to. Only the weights of the
    selected experts are read.

    .. code-block:: python

        from obelisk.nn import ExpertLinear

        layer = ExpertLinear(32, 2880, 5760)
        assert layer.weight.shape == [32, 2880, 5760]

    Args:
        num_experts: The number of projections.
        in_dim: The size of the last dimension of the input.
        out_dim: The size of the last dimension of the result.
        weight_dtype: The dtype of the projection matrices. Defaults to that of other parameters.
        out_dtype: The dtype of the result. Defaults to that of the input.
    """

    weight: Tensor
    """The projection matrices, of shape ``[num_experts, in_dim, out_dim]``."""

    bias: Tensor
    """What is added to the projections, of shape ``[num_experts, out_dim]``."""

    out_dtype: DType | None
    """The dtype of the result, or ``None`` for that of the input."""

    def __init__(
        self,
        num_experts: DimLike,
        in_dim: DimLike,
        out_dim: DimLike,
        *,
        weight_dtype: DType | None = None,
        out_dtype: DType | None = None,
    ) -> None:
        self.weight = Tensor.declare([num_experts, in_dim, out_dim], weight_dtype)
        self.bias = Tensor.declare([num_experts, out_dim])
        self.out_dtype = out_dtype

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the arguments of the constructor."""
        num_experts, in_dim, out_dim = self.weight.shape
        yield "num_experts", num_experts
        yield "in_dim", in_dim
        yield "out_dim", out_dim
        yield "weight_dtype", self.weight.dtype
        yield "out_dtype", self.out_dtype, None

    def forward(self, x: Tensor, experts: Tensor) -> Tensor:
        """Returns each row of ``x`` projected by its expert.

        Args:
            x: The rows, of shape ``[..., in_dim]``.
            experts: The expert of each row, an integer tensor of shape ``[...]``.
        """
        # In float32 the sum is rounded once, and not already before the bias.
        product = F.vecmat(x, F.take(self.weight, experts), out_dtype=DType.float32)
        result = product + F.cast(F.take(self.bias, experts), DType.float32)
        return F.cast(result, self.out_dtype or x.dtype)
