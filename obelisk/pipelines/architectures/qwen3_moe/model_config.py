"""Hyperparameters of Qwen3 MoE models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from obelisk.dtype import DType

from ..decoder_common import DecoderConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Qwen3MoeConfig(DecoderConfig):
    """Hyperparameters of a Qwen3 model with experts in all layers."""

    architecture: ClassVar[str] = "qwen3_moe"
    qk_norm: ClassVar[bool] = True

    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    tie_word_embeddings: bool = False

    moe_intermediate_size: int
    """The hidden size of an expert. No layer uses ``intermediate_size``."""

    num_experts: int
    """The number of experts in each layer."""

    num_experts_per_tok: int
    """How many of them each token goes to."""

    norm_topk_prob: bool = True
    """Whether the weights of the chosen experts add up to 1. The model supports nothing else."""

    @classmethod
    def qwen3_30b_a3b_4bit(cls) -> Qwen3MoeConfig:
        """Returns the hyperparameters of ``mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit``."""
        return cls(
            hidden_size=2048,
            intermediate_size=6144,
            num_hidden_layers=48,
            num_attention_heads=32,
            num_key_value_heads=4,
            moe_intermediate_size=768,
            num_experts=128,
            num_experts_per_tok=8,
            weight_dtype=DType.affine4,
        )
