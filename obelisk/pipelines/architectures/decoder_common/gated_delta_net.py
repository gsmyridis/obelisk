"""A recurrence that models have in place of attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, TensorType
from obelisk.nn import Linear, Module, RMSNorm
from obelisk.tensor import Tensor

from .decoder import TokenMixer
from .model_config import DecoderConfig

KEY_EPS = 1e-6
"""What is added to the sums of squares that queries and keys are normalized by. No ``config.json``
has it."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GatedDeltaConfig(DecoderConfig):
    """Hyperparameters of a model with a recurrence in some layers."""

    layer_types: tuple[str, ...]
    """What each layer is, such as ``full_attention``, or ``linear_attention``, which is the
    recurrence."""

    linear_num_value_heads: int
    """The heads of the recurrence, each with a state."""

    linear_num_key_heads: int
    """Its queries and keys, each shared by a group of heads."""

    linear_key_head_dim: int = 128
    """The size of one of its queries or keys."""

    linear_value_head_dim: int = 128
    """The size of one of its values."""

    linear_conv_kernel_dim: int = 4
    """The number of tokens that its queries, keys and values are convolved over."""

    linear_num_householder: int = 1
    """The number of keys and values that one token stores."""

    @property
    def linear_mixed_dim(self) -> int:
        """The size of a token's queries, keys and values for the recurrence, packed together."""
        stored = self.linear_num_householder
        keys = self.linear_num_key_heads * self.linear_key_head_dim
        values = self.linear_num_value_heads * self.linear_value_head_dim
        return (stored + 1) * keys + stored * values


class GatedDeltaNet(TokenMixer):
    """A layer whose memory of the tokens so far has a fixed size.

    See :func:`obelisk.graph.ops.gated_delta` for the recurrence. What each head has read is
    normalized and passes a gate, like the hidden layer of a :class:`obelisk.nn.SwiGLU`.

    .. code-block:: python

        from obelisk.pipelines.architectures.decoder_common import GatedDeltaNet
        from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5Config

        layer = GatedDeltaNet(Qwen3_5Config.qwen3_8_27b_4bit())
        assert layer.in_proj.weight.shape == [5120, 10336]

    Args:
        config: The hyperparameters of the model.
    """

    config: GatedDeltaConfig
    """The hyperparameters of the model."""

    in_proj: Linear
    """The projection to queries, keys, values, and for each head how much is stored and how fast it
    forgets, packed in that order."""

    gate_proj: Linear
    """The projection that decides how much of the result passes."""

    out_proj: Linear
    """The projection back to ``hidden_size``."""

    conv: Tensor
    """The filter over the last tokens for each column of queries, keys and values."""

    decay_log: Tensor
    """The logarithm of how fast each head forgets."""

    decay_bias: Tensor
    """What is added to what a token says about that."""

    norm: Module[[Tensor], Tensor]
    """The normalization of what the heads have read."""

    def __init__(self, config: GatedDeltaConfig) -> None:
        self.config = config
        heads = config.linear_num_value_heads
        values = heads * config.linear_value_head_dim
        numbers = (config.linear_num_householder + 1) * heads

        def linear(in_dim: int, out_dim: int) -> Linear:
            return Linear(in_dim, out_dim, weight_dtype=config.weight_dtype)

        self.in_proj = linear(config.hidden_size, config.linear_mixed_dim + numbers)
        self.gate_proj = linear(config.hidden_size, values)
        self.out_proj = linear(values, config.hidden_size)
        self.conv = Tensor.declare(
            [config.linear_mixed_dim, config.linear_conv_kernel_dim]
        )
        self.decay_log = Tensor.declare([heads])
        self.decay_bias = Tensor.declare([heads])
        self.norm = self.make_norm()

    def make_norm(self) -> Module[[Tensor], Tensor]:
        """Returns the normalization that :meth:`gate_heads` uses."""
        return RMSNorm(self.config.linear_value_head_dim, self.config.rms_norm_eps)

    def gate_heads(self, read: Tensor, gate: Tensor) -> Tensor:
        """Normalizes what the heads have read, and lets through what ``gate`` says.

        Both and the result have the shape ``[batch, heads * value_dim]``.
        """
        config = self.config
        batch, values = read.shape
        heads, size = config.linear_num_value_heads, config.linear_value_head_dim
        shape: list[DimLike] = [batch, heads, size]
        normalized = self.norm(F.reshape(read, shape))
        return F.reshape(normalized, [batch, values]) * F.silu(gate)

    def forward(
        self,
        x: Tensor,
        history: Tensor,
        state: Tensor,
        cos: Tensor | None,
        sin: Tensor | None,
        pos: Tensor,
    ) -> Tensor:
        """Returns what each token reads from the memory, and updates that.

        Args:
            x: The representation of each new token, of shape ``[batch, hidden_size]``.
            history: The queries, keys and values of the last tokens.
            state: The matrix of each head.
            cos: Not used, because the order of the tokens is in the recurrence.
            sin: Not used.
            pos: The position of each new token, of shape ``[batch]``.
        """
        # First, so that the GPU computes both projections at once.
        gate = self.gate_proj(x)
        read = F.gated_delta(
            self.in_proj(x),
            self.conv,
            history,
            state,
            self.decay_log,
            self.decay_bias,
            pos,
            eps=KEY_EPS,
        )
        return self.out_proj(self.gate_heads(read, gate))

    def state_types(
        self, sequences: Sequence[DimLike], max_seq_len: DimLike
    ) -> tuple[TensorType, TensorType]:
        """The types of ``history`` and ``state``."""
        config = self.config
        history = [config.linear_conv_kernel_dim - 1, config.linear_mixed_dim]
        state = [
            config.linear_num_value_heads,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        ]
        return (
            TensorType(self.conv.dtype, [*sequences, *history], self.device),
            TensorType(DType.float32, [*sequences, *state], self.device),
        )
