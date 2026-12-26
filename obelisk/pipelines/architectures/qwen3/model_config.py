"""Hyperparameters of Qwen3 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Qwen3Config:
    """Hyperparameters of a dense Qwen3 (or Llama 3) model.

    The fields have the names of the checkpoint's ``config.json``, except for ``qk_norm``,
    which HuggingFace implies by the model class. The defaults are what the published
    Qwen3 sizes have in common.
    """

    hidden_size: int
    """The size of the vector that represents a token between layers."""

    intermediate_size: int
    """The hidden size of the feed-forward layers."""

    num_hidden_layers: int
    """The number of decoder layers."""

    num_attention_heads: int
    """The number of query heads."""

    num_key_value_heads: int
    """The number of key and value heads, each shared by a group of query heads."""

    head_dim: int = 128
    """The size of one attention head. It need not be
    ``hidden_size / num_attention_heads``."""

    vocab_size: int = 151936
    """The number of rows of the embedding, and of logits."""

    rms_norm_eps: float = 1e-6
    """The epsilon of every RMS normalization."""

    rope_theta: float = 1_000_000.0
    """The base of the rotation angles. See :func:`obelisk.nn.rope_tables`."""

    tie_word_embeddings: bool = True
    """Whether the LM head is the transpose of the embedding rather than its own weight."""

    qk_norm: bool = True
    """Whether each query and key head is RMS-normalized. Qwen3 does, Llama 3 does not."""

    max_position_embeddings: int = 4096
    """The length of the KV caches if :meth:`Qwen3ForCausalLM.trace_decode` is not given
    one. It is not the longest context that the checkpoint was trained for."""

    @property
    def qkv_dim(self) -> int:
        """The size of a token's queries, keys and values packed together."""
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim

    @property
    def kv_dim(self) -> int:
        """The size of one row of a KV cache."""
        return self.num_key_value_heads * self.head_dim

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

    def check_checkpoint(self, huggingface_config: Mapping[str, Any]) -> None:
        """Checks that a checkpoint has these hyperparameters.

        A megakernel is compiled for fixed ones. Some differences, such as another
        ``rope_theta``, change no shape and would otherwise only show as wrong output.

        Args:
            huggingface_config: The content of the checkpoint's ``config.json``.

        Raises:
            ValueError: If a value differs or is missing.
        """
        # transformers 5 nests `rope_theta` and transformers 4 does not.
        nested = huggingface_config.get("rope_parameters") or {}
        theirs = {"rope_theta": nested.get("rope_theta"), **huggingface_config}
        wrong = {
            name: (getattr(self, name), theirs.get(name))
            for name in (
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "vocab_size",
                "rms_norm_eps",
                "rope_theta",
                "tie_word_embeddings",
            )
            if getattr(self, name) != theirs.get(name)
        }
        if wrong:
            raise ValueError(f"(compiled, checkpoint) values differ: {wrong}")
