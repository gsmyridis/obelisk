"""The mixture of experts of GPT-OSS."""

from __future__ import annotations

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.nn import MixtureOfExperts
from obelisk.tensor import Tensor

SILU_SCALE = 1.702
"""The gate of an expert is ``g * sigmoid(SILU_SCALE * g)``. The ``config.json`` of the published
models does not have this value: it is in the code of the model."""


class GptOssMixtureOfExperts(MixtureOfExperts):
    """A mixture of experts with biases, whose two hidden projections are clamped.

    An expert computes ``down_proj(gate * sigmoid(1.702 * gate) * (up + 1))``.

    .. code-block:: python

        from obelisk.pipelines.architectures.gpt_oss import GptOssMixtureOfExperts

        moe = GptOssMixtureOfExperts(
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
        super().__init__(
            dim,
            hidden_dim,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            expert_dtype=expert_dtype,
            bias=True,
        )
        self.clamp = clamp

    def combine(self, gate: Tensor, up: Tensor) -> Tensor:
        """Returns the hidden values of the experts from their two projections, in ``float32``."""

        def constant(value: float) -> Tensor:
            scalar = F.constant(value, gate.dtype, gate.device)
            return F.broadcast_to(scalar, gate.shape)

        gate = F.min(gate, constant(self.clamp))
        up = F.max(F.min(up, constant(self.clamp)), constant(-self.clamp))
        # silu(a * g) is a * g * sigmoid(a * g).
        gate = F.silu(gate * constant(SILU_SCALE)) * constant(1 / SILU_SCALE)
        return gate * (up + constant(1.0))
