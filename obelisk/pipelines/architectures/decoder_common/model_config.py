"""Hyperparameters that dense causal language models have in common."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from obelisk.nn import Llama3RopeScaling


@dataclass(frozen=True, slots=True, kw_only=True)
class DecoderConfig:
    """Hyperparameters of a dense decoder-only model.

    Each architecture has a subclass, which gives defaults for what its published sizes have
    in common. The fields have the names of the checkpoint's ``config.json``.
    """

    architecture: ClassVar[str]
    """The name of the architecture, which is that of its package."""

    qk_norm: ClassVar[bool]
    """Whether each query and key head is RMS-normalized. A property of the architecture,
    which no ``config.json`` mentions."""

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

    head_dim: int
    """The size of one attention head. It need not be
    ``hidden_size / num_attention_heads``."""

    vocab_size: int
    """The number of rows of the embedding, and of logits."""

    rms_norm_eps: float
    """The epsilon of every RMS normalization."""

    rope_theta: float
    """The base of the rotation angles. See :func:`obelisk.nn.rope_tables`."""

    tie_word_embeddings: bool
    """Whether the LM head is the transpose of the embedding rather than its own weight."""

    rope_scaling: Llama3RopeScaling | None = None
    """How the rotations are slowed down for long contexts, or ``None`` if they are not."""

    max_position_embeddings: int = 4096
    """The length of the KV caches if ``trace_decode`` is not given one. It is not the
    longest context that the checkpoint was trained for."""

    @property
    def qkv_dim(self) -> int:
        """The size of a token's queries, keys and values packed together."""
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim

    @property
    def kv_dim(self) -> int:
        """The size of one row of a KV cache."""
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Self:
        """Returns the config that :func:`dataclasses.asdict` made ``values`` from."""
        scaling = values["rope_scaling"]
        return cls(
            **{
                **values,
                "rope_scaling": scaling and Llama3RopeScaling(**scaling),
            }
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
        theirs = {
            "rope_theta": nested.get("rope_theta"),
            **huggingface_config,
            "rope_scaling": _rope_scaling(huggingface_config),
        }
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
                "rope_scaling",
                "tie_word_embeddings",
            )
            if getattr(self, name) != theirs.get(name)
        }
        if wrong:
            raise ValueError(f"(compiled, checkpoint) values differ: {wrong}")


def _rope_scaling(
    huggingface_config: Mapping[str, Any],
) -> Llama3RopeScaling | dict[str, Any] | None:
    """The scaling of a ``config.json``, or its raw values if it is unsupported.

    Raw values equal no :class:`~obelisk.nn.Llama3RopeScaling`, so the checkpoint is rejected.
    """
    # transformers 4 has `rope_scaling`, and transformers 5 `rope_parameters`.
    raw = (
        huggingface_config.get("rope_scaling")
        or huggingface_config.get("rope_parameters")
        or {}
    )
    # Older checkpoints call it `type`.
    kind = raw.get("rope_type", raw.get("type", "default"))
    if kind == "default":
        return None
    names = [field.name for field in dataclasses.fields(Llama3RopeScaling)]
    if kind != "llama3" or not raw.keys() >= set(names):
        return dict(raw)
    return Llama3RopeScaling(**{name: raw[name] for name in names})
