"""Hyperparameters of Llama 3 models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from obelisk.dtype import DType
from obelisk.nn import Llama3RopeScaling

from ..decoder_common import DecoderConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Llama3Config(DecoderConfig):
    """Hyperparameters of a text-only Llama 3 model."""

    architecture: ClassVar[str] = "llama3"
    qk_norm: ClassVar[bool] = False

    # Only the two sizes of Llama 3.2 tie the embeddings, so `tie_word_embeddings` and
    # `head_dim`, which also varies, have no default.
    vocab_size: int = 128256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0

    @classmethod
    def llama3_2_1b(cls) -> Llama3Config:
        """Returns the hyperparameters of ``meta-llama/Llama-3.2-1B``."""
        return cls(
            hidden_size=2048,
            intermediate_size=8192,
            num_hidden_layers=16,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=64,
            tie_word_embeddings=True,
            rope_scaling=_LLAMA_3_2_ROPE_SCALING,
        )

    @classmethod
    def llama3_2_3b(cls) -> Llama3Config:
        """Returns the hyperparameters of ``meta-llama/Llama-3.2-3B``."""
        return cls(
            hidden_size=3072,
            intermediate_size=8192,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            tie_word_embeddings=True,
            rope_scaling=_LLAMA_3_2_ROPE_SCALING,
        )

    @classmethod
    def llama3_2_3b_4bit(cls) -> Llama3Config:
        """Returns the hyperparameters of ``mlx-community/Llama-3.2-3B-Instruct-4bit``."""
        return replace(cls.llama3_2_3b(), weight_dtype=DType.affine4)


_LLAMA_3_2_ROPE_SCALING = Llama3RopeScaling(
    factor=32.0,
    low_freq_factor=1.0,
    high_freq_factor=4.0,
    original_max_position_embeddings=8192,
)
