"""The Qwen3.5 model."""

from __future__ import annotations

from collections.abc import Sequence

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, TensorType
from obelisk.nn import Linear
from obelisk.tensor import Tensor

from ..decoder_common import DecoderForCausalLM, TokenMixer
from .model_config import Qwen3_5Config


class GatedDeltaNet(TokenMixer):
    """A layer whose memory of the tokens so far has a fixed size.

    See :func:`obelisk.graph.ops.gated_delta` for the recurrence. What it returns passes a gate,
    like the hidden layer of a :class:`obelisk.nn.SwiGLU`.

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3_5 import GatedDeltaNet, Qwen3_5Config

        layer = GatedDeltaNet(Qwen3_5Config.qwen3_8_27b_4bit())
        assert layer.in_proj.weight.shape == [5120, 10336]

    Args:
        config: The hyperparameters of the model.
    """

    config: Qwen3_5Config
    """The hyperparameters of the model."""

    in_proj: Linear
    """The projection to queries, keys, values, and two numbers per head, packed in that order.
    These say how much is stored and how fast the head forgets."""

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

    norm_weight: Tensor
    """The gain of the normalization of each head."""

    def __init__(self, config: Qwen3_5Config) -> None:
        self.config = config
        heads = config.linear_num_value_heads
        values = heads * config.linear_value_head_dim

        def linear(in_dim: int, out_dim: int) -> Linear:
            return Linear(in_dim, out_dim, weight_dtype=config.weight_dtype)

        self.in_proj = linear(config.hidden_size, config.linear_mixed_dim + 2 * heads)
        self.gate_proj = linear(config.hidden_size, values)
        self.out_proj = linear(values, config.hidden_size)
        self.conv = Tensor.declare(
            [config.linear_mixed_dim, config.linear_conv_kernel_dim]
        )
        self.decay_log = Tensor.declare([heads])
        self.decay_bias = Tensor.declare([heads])
        self.norm_weight = Tensor.declare([config.linear_value_head_dim])

    def forward(
        self,
        x: Tensor,
        history: Tensor,
        state: Tensor,
        cos: Tensor,
        sin: Tensor,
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
        heads = F.gated_delta(
            self.in_proj(x),
            self.conv,
            history,
            state,
            self.decay_log,
            self.decay_bias,
            self.norm_weight,
            pos,
            eps=self.config.rms_norm_eps,
        )
        return self.out_proj(heads * F.silu(self.gate_proj(x)))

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


class Qwen3_5ForCausalLM(DecoderForCausalLM):
    """A Qwen3.5 language model that reads one token per sequence and predicts the next.

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM(Qwen3_5Config.qwen3_8_27b_4bit())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """

    config: Qwen3_5Config
    """The hyperparameters of the model."""

    def make_mixer(self, layer: int) -> TokenMixer:
        """Returns a recurrence for the layers that have one, and attention for the others."""
        if self.config.layer_types[layer] == "linear_attention":
            return GatedDeltaNet(self.config)
        return super().make_mixer(layer)
