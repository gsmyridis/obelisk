"""A feed-forward layer of many, of which each token uses a few."""

from __future__ import annotations

from .. import functional as F
from ..dtype import DType
from ..tensor import Tensor
from .expert_linear import ExpertLinear
from .linear import Linear
from .module import Module


class MixtureOfExperts(Module[[Tensor], Tensor]):
    """Sends each token to a few of many feed-forward layers and adds up what they return.

    The router gives a score to each expert. The softmax over the best few weighs their
    results. An expert is a gated layer: ``down_proj(silu(gate_proj(x)) * up_proj(x))``. A
    subclass can combine the two hidden projections in another way.

    .. code-block:: python

        from obelisk.nn import MixtureOfExperts

        moe = MixtureOfExperts(2048, 768, num_experts=128, experts_per_token=8)
        assert moe.down_proj.weight.shape == [128, 768, 2048]

    Args:
        dim: The size of the last dimension of the input and of the result.
        hidden_dim: The hidden size of each expert.
        num_experts: The number of experts.
        experts_per_token: How many of them each token goes to.
        expert_dtype: The dtype of the projection matrices of the experts. Defaults to that of
            other parameters.
        bias: Whether the router and the projections add a bias.
    """

    router: Linear
    """The projection to one score per expert."""

    gate_proj: ExpertLinear
    """The projection that decides how much of the other one passes."""

    up_proj: ExpertLinear
    """The projection that is scaled."""

    down_proj: ExpertLinear
    """The projection back to ``dim``."""

    experts_per_token: int
    """How many experts each token goes to."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        num_experts: int,
        experts_per_token: int,
        expert_dtype: DType | None = None,
        bias: bool = False,
    ) -> None:
        def expert_linear(in_dim: int, out_dim: int) -> ExpertLinear:
            return ExpertLinear(
                num_experts,
                in_dim,
                out_dim,
                weight_dtype=expert_dtype,
                out_dtype=DType.float32,
                bias=bias,
            )

        self.router = Linear(dim, num_experts, bias=bias)
        self.gate_proj = expert_linear(dim, hidden_dim)
        self.up_proj = expert_linear(dim, hidden_dim)
        self.down_proj = expert_linear(hidden_dim, dim)
        self.experts_per_token = experts_per_token

    def combine(self, gate: Tensor, up: Tensor) -> Tensor:
        """Returns the hidden values of the experts from their two projections, in ``float32``."""
        return F.silu(gate) * up

    def forward(self, x: Tensor) -> Tensor:
        """Returns the result for each token, of the same type as ``x``.

        Args:
            x: The tokens, of shape ``[batch, dim]``.
        """
        batch, dim = x.shape
        weights, experts = F.top_k_softmax(self.router(x), self.experts_per_token)
        copies = F.broadcast_to(x, [batch, self.experts_per_token, dim], dims=[0, 2])
        gate = self.gate_proj(copies, experts)
        up = self.up_proj(copies, experts)
        hidden = F.cast(self.combine(gate, up), x.dtype)
        y = self.down_proj(hidden, experts)
        weighted = y * F.broadcast_to(weights, y.shape, dims=[0, 1])
        return F.cast(F.sum(weighted, 1), x.dtype)
