"""Hyperparameters of Qwen3 models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from obelisk.dtype import DType

from ..decoder_common import DecoderConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Qwen3Config(DecoderConfig):
    """Hyperparameters of a dense Qwen3 model."""

    architecture: ClassVar[str] = "qwen3"
    qk_norm: ClassVar[bool] = True

    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True

    @classmethod
    def qwen3_1_7b(cls) -> Qwen3Config:
        """Returns the hyperparameters of ``Qwen/Qwen3-1.7B``."""
        return cls(
            hidden_size=2048,
            intermediate_size=6144,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
        )

    @classmethod
    def qwen3_8b(cls) -> Qwen3Config:
        """Returns the hyperparameters of ``Qwen/Qwen3-8B``."""
        return cls(
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            tie_word_embeddings=False,
        )

    @classmethod
    def qwen3_8b_4bit(cls) -> Qwen3Config:
        """Returns the hyperparameters of ``mlx-community/Qwen3-8B-4bit``."""
        return replace(cls.qwen3_8b(), weight_dtype=DType.affine4)
