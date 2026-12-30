"""Hyperparameters of Qwen3.5 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from obelisk.dtype import DType

from ..decoder_common import DecoderConfig, GatedDeltaConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Qwen3_5Config(GatedDeltaConfig):
    """Hyperparameters of the language model of a Qwen3.5 checkpoint."""

    architecture: ClassVar[str] = "qwen3_5"
    qk_norm: ClassVar[bool] = True
    attention_gate: ClassVar[bool] = True

    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    tie_word_embeddings: bool = False

    partial_rotary_factor: float = 0.25
    """The part of each attention head that is rotated."""

    def check_checkpoint(self, huggingface_config: Mapping[str, Any]) -> None:
        """As for any decoder. The checkpoint also has a model for images, and nests the values."""
        # It does not mention that a token stores one value.
        values = {"linear_num_householder": 1, **huggingface_config}
        DecoderConfig.check_checkpoint(
            self, {**values, **huggingface_config["text_config"]}
        )

    @classmethod
    def qwen3_8_27b_4bit(cls) -> Qwen3_5Config:
        """Returns the hyperparameters of ``mlx-community/Qwen3.8-27B-4bit``."""
        layers = 64
        return cls(
            hidden_size=5120,
            intermediate_size=17408,
            num_hidden_layers=layers,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=256,
            layer_types=(*["linear_attention"] * 3, "full_attention") * (layers // 4),
            linear_num_value_heads=48,
            linear_num_key_heads=16,
            weight_dtype=DType.affine4,
        )
