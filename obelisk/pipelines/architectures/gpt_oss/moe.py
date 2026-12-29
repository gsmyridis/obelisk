"""The mixture of experts of GPT-OSS."""

from __future__ import annotations

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.nn import ExpertLinear, Linear, Module
from obelisk.tensor import Tensor

SILU_SCALE = 1.702
"""The gate of an expert is ``g * sigmoid(SILU_SCALE * g)``. The ``config.json`` of the published
models does not have this value: it is in the code of the model."""


class MixtureOfExperts(Module[[Tensor], Tensor]):
    """Sends each token to a few of many feed-forward layers and adds up what they return.

    The router gives a score to each expert. The softmax over the best few weighs their
    results. An expert is a gated layer whose two hidden projections are clamped:
    ``down_proj(gate * sigmoid(1.702 * gate) * (up + 1))``.

    .. code-block:: python

        from obelisk.pipelines.architectures.gpt_oss import MixtureOfExperts

        moe = MixtureOfExperts(
            2880, 2880, num_experts=32, experts_per_token=4, clamp=7.0
        )
        assert moe.down_proj.weight.shape == [32, 2880, 2880]

    Args:
        dim: The size of the last dimension of the input and of the result.
        hidden_dim: The hidden size of each expert.
        num_experts: The number of experts.
        experts_per_token: How many of them each token goes to.
        clamp: The largest absolute value of ``up``, and the largest value of ``gate``.
        expert_dtype: The dtype of the projection matrices of the experts. Defaults to that of
            other parameters.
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

    clamp: float
    """The largest absolute value of ``up``, and the largest value of ``gate``."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        num_experts: int,
        experts_per_token: int,
        clamp: float,
        expert_dtype: DType | None = None,
    ) -> None:
        def expert_linear(in_dim: int, out_dim: int) -> ExpertLinear:
            return ExpertLinear(
                num_experts,
                in_dim,
                out_dim,
                weight_dtype=expert_dtype,
                out_dtype=DType.float32,
            )

        self.router = Linear(dim, num_experts, bias=True)
        self.gate_proj = expert_linear(dim, hidden_dim)
        self.up_proj = expert_linear(dim, hidden_dim)
        self.down_proj = expert_linear(hidden_dim, dim)
        self.experts_per_token = experts_per_token
        self.clamp = clamp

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

        def constant(value: float) -> Tensor:
            scalar = F.constant(value, gate.dtype, x.device)
            return F.broadcast_to(scalar, gate.shape)

        gate = F.min(gate, constant(self.clamp))
        up = F.max(F.min(up, constant(self.clamp)), constant(-self.clamp))
        # silu(a * g) is a * g * sigmoid(a * g).
        gate = F.silu(gate * constant(SILU_SCALE)) * constant(1 / SILU_SCALE)
        hidden = F.cast(gate * (up + constant(1.0)), x.dtype)
        y = self.down_proj(hidden, experts)
        weighted = y * F.broadcast_to(weights, y.shape, dims=[0, 1])
        return F.cast(F.sum(weighted, 1), x.dtype)
