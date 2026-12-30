"""Hyperparameters of GPT-OSS models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from obelisk.nn import RopeScaling, YarnRopeScaling

from ..decoder_common import DecoderConfig

SLIDING_ATTENTION, FULL_ATTENTION = "sliding_attention", "full_attention"
"""What ``config.json`` calls the two kinds of layers."""

ROPE_SCALING = YarnRopeScaling(
    factor=32.0,
    beta_slow=1.0,
    beta_fast=32.0,
    original_max_position_embeddings=4096,
)
"""What the published models use."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GptOssConfig(DecoderConfig):
    """Hyperparameters of a GPT-OSS model."""

    architecture: ClassVar[str] = "gpt_oss"
    qk_norm: ClassVar[bool] = False
    attention_bias: ClassVar[bool] = True
    attention_sinks: ClassVar[bool] = True

    head_dim: int = 64
    vocab_size: int = 201088
    rms_norm_eps: float = 1e-5
    rope_theta: float = 150_000.0
    tie_word_embeddings: bool = False
    rope_scaling: RopeScaling | None = ROPE_SCALING

    layer_types: tuple[str, ...]
    """For each layer, whether its attention has a window: ``"sliding_attention"`` or
    ``"full_attention"``."""

    sliding_window: int = 128
    """How many tokens a query attends to at most in the layers with a window."""

    num_local_experts: int
    """The number of experts in each layer."""

    num_experts_per_tok: int = 4
    """How many of them each token goes to."""

    swiglu_limit: float = 7.0
    """The bound of the hidden values of an expert. See :class:`.GptOssMixtureOfExperts`."""

    def attention_window(self, layer: int) -> int | None:
        """How many tokens a query of layer ``layer`` attends to at most, or ``None`` for all."""
        is_sliding = self.layer_types[layer] == SLIDING_ATTENTION
        return self.sliding_window if is_sliding else None

    @classmethod
    def gpt_oss_20b(cls) -> GptOssConfig:
        """Returns the hyperparameters of ``openai/gpt-oss-20b``."""
        return cls(
            hidden_size=2880,
            intermediate_size=2880,
            num_hidden_layers=24,
            num_attention_heads=64,
            num_key_value_heads=8,
            layer_types=(SLIDING_ATTENTION, FULL_ATTENTION) * 12,
            num_local_experts=32,
        )
