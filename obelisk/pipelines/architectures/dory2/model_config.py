"""Hyperparameters of Dory 2.0 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from ..decoder_common import DecoderConfig, GatedDeltaConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Dory2Config(GatedDeltaConfig):
    """Hyperparameters of a Dory 2.0 model.

    A layer is either a recurrence, attention or a feed-forward layer. The recurrent layers, which
    are those in the middle, run ``num_loops`` times.
    """

    architecture: ClassVar[str] = "dory2"
    qk_norm: ClassVar[bool] = False

    vocab_size: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float | None = None
    tie_word_embeddings: bool = False

    num_loops: int
    """How often the recurrent layers run. More loops give better answers and take longer. It is
    chosen when the model is compiled, and is not the default of the checkpoint."""

    n_input_layers: int
    """The number of layers before the recurrent ones."""

    n_recurrent_layers: int
    """The number of layers that run in every loop."""

    n_output_layers: int
    """The number of layers after the last loop."""

    loop_conditioning_max_loops: int
    """The largest number of loops that the model was trained for."""

    loop_conditioning_hidden_size: int
    """The size of the vector that tells a layer which loop it runs in."""

    loop_adapter_rank: int
    """The inner size of the low-rank projection in each layer that knows its loop."""

    def __post_init__(self) -> None:
        if not 1 <= self.num_loops <= self.loop_conditioning_max_loops:
            raise ValueError(
                f"num_loops must be from 1 to {self.loop_conditioning_max_loops}, "
                f"got {self.num_loops}"
            )

    @property
    def recurrent_layers(self) -> range:
        """The layers that run in every loop."""
        return range(self.n_input_layers, self.n_input_layers + self.n_recurrent_layers)

    @property
    def output_layers(self) -> range:
        """The layers after the last loop."""
        return range(self.recurrent_layers.stop, self.num_hidden_layers)

    def check_checkpoint(self, huggingface_config: Mapping[str, Any]) -> None:
        """As for any decoder, but for any number of loops."""
        DecoderConfig.check_checkpoint(
            self, {**huggingface_config, "num_loops": self.num_loops}
        )
        # Without it the loops would have no `input_mix`.
        if not huggingface_config.get("loop_input_mixing"):
            raise ValueError("a Dory 2.0 checkpoint without loop_input_mixing")

    @classmethod
    def dory2_4b(cls, *, num_loops: int = 2) -> Dory2Config:
        """Returns the hyperparameters of ``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``.

        Args:
            num_loops: How often the recurrent layers run. Defaults to what NVIDIA recommends.
        """
        pair = ("linear_attention", "mlp")
        with_attention = ("linear_attention", "full_attention", "mlp")
        period = (*pair * 2, *with_attention)
        return cls(
            hidden_size=3072,
            intermediate_size=12288,
            num_hidden_layers=52,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            layer_types=(*period * 5, *pair * 3, *with_attention, *pair * 4),
            linear_num_value_heads=96,
            linear_num_key_heads=8,
            linear_key_head_dim=64,
            linear_value_head_dim=32,
            linear_num_householder=3,
            num_loops=num_loops,
            n_input_layers=14,
            n_recurrent_layers=24,
            n_output_layers=14,
            loop_conditioning_max_loops=4,
            loop_conditioning_hidden_size=256,
            loop_adapter_rank=256,
        )
