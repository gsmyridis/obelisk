"""Feed-forward layers."""

from __future__ import annotations

from .. import functional as F
from ..dtype import DType
from ..tensor import Tensor
from .linear import Linear
from .module import Module
from .norm import RMSNorm


class SwiGLU(Module[[Tensor], Tensor]):
    """A gated feed-forward layer: ``down_proj(silu(gate_proj(x)) * up_proj(x))``.

    See `GLU Variants Improve Transformer <https://arxiv.org/abs/2002.05202>`_.

    Args:
        dim: The size of the last dimension of the input and of the result.
        hidden_dim: The size that ``gate_proj`` and ``up_proj`` project to.
        weight_dtype: The dtype of the projection matrices. Defaults to that of other parameters.
    """

    gate_proj: Linear
    """The projection that is passed through SiLU to scale the other one."""

    up_proj: Linear
    """The projection that is scaled."""

    down_proj: Linear
    """The projection back to ``dim``."""

    def __init__(
        self, dim: int, hidden_dim: int, *, weight_dtype: DType | None = None
    ) -> None:
        self.gate_proj = Linear(dim, hidden_dim, weight_dtype=weight_dtype)
        self.up_proj = Linear(dim, hidden_dim, weight_dtype=weight_dtype)
        self.down_proj = Linear(hidden_dim, dim, weight_dtype=weight_dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Returns the result of the layer, of the same type as ``x``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SwiGLUBlock(Module[[Tensor], Tensor]):
    """The feed-forward half of a transformer layer: ``x + mlp(norm(x))``.

    .. code-block:: python

        from obelisk.graph import TensorType
        from obelisk.nn import SwiGLUBlock

        block = SwiGLUBlock(2048, 6144)  # the sizes of Qwen3-1.7B
        x_type = TensorType(block.dtype, ["batch", 2048], device=block.device)
        graph = block.trace(x_type, name="mlp")
        assert graph.emit_mojo().num_task_families == 2

    Args:
        dim: The size of the last dimension of the input and of the result.
        hidden_dim: The hidden size of the feed-forward layer.
        eps: The epsilon of the normalization. Defaults to ``1e-6``.
    """

    norm: RMSNorm
    """The normalization of the input."""

    mlp: SwiGLU
    """The feed-forward layer."""

    def __init__(self, dim: int, hidden_dim: int, eps: float = 1e-6) -> None:
        self.norm = RMSNorm(dim, eps)
        self.mlp = SwiGLU(dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` plus the result of the feed-forward layer."""
        return x + self.mlp(self.norm(x))
