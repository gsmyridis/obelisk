"""Hyperparameters that causal language models have in common."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from obelisk import affine4
from obelisk.dtype import DType
from obelisk.nn.rope import (
    Llama3RopeScaling,
    RopeScaling,
    YarnRopeScaling,
    rope_tables,
)

ROPE_SCALINGS = (Llama3RopeScaling, YarnRopeScaling)
"""The scalings of RoPE that a checkpoint may ask for."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DecoderConfig:
    """Hyperparameters of a decoder-only model.

    Each architecture has a subclass, which gives defaults for what its published sizes have
    in common. The fields have the names of the checkpoint's ``config.json``.
    """

    architecture: ClassVar[str]
    """The name of the architecture, which is that of its package."""

    qk_norm: ClassVar[bool]
    """Whether each query and key head is RMS-normalized. A property of the architecture,
    which no ``config.json`` mentions."""

    attention_bias: ClassVar[bool] = False
    """Whether the projections of attention add a bias."""

    attention_sinks: ClassVar[bool] = False
    """Whether each query head has a learned score that takes part in its softmax without a token
    behind it, so that a head can attend to nothing."""

    attention_gate: ClassVar[bool] = False
    """Whether the elements of all heads are scaled by the sigmoid of one more projection."""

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

    rope_theta: float | None
    """The base of the rotation angles, or ``None`` if queries and keys are not rotated. See
    :func:`obelisk.nn.rope_tables`."""

    tie_word_embeddings: bool
    """Whether the LM head is the transpose of the embedding rather than its own weight."""

    rope_scaling: RopeScaling | None = None
    """How the rotations are slowed down for long contexts, or ``None`` if they are not."""

    weight_dtype: DType | None = None
    """The type of the matrices that projections multiply by, or ``None`` for that of the other
    parameters. Checkpoints that MLX quantized to 4 bits have :attr:`.DType.affine4`."""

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

    def attention_window(self, layer: int) -> int | None:
        """How many tokens a query of layer ``layer`` attends to at most, or ``None`` for all."""
        return None

    def rope_tables(self, max_seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns the tables of :func:`obelisk.nn.rope_tables` for ``max_seq_len`` positions.

        Raises:
            ValueError: If the model rotates nothing.
        """
        if self.rope_theta is None:
            raise ValueError(f"{self.architecture} does not rotate queries and keys")
        return rope_tables(
            max_seq_len, self.head_dim, self.rope_theta, scaling=self.rope_scaling
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Self:
        """Returns the config that :func:`dataclasses.asdict` made ``values`` from."""
        # A file has neither the class of the scaling, which its fields tell, nor tuples.
        values = {name: _hashable(value) for name, value in values.items()}
        if scaling := values["rope_scaling"]:
            kind = next(c for c in ROPE_SCALINGS if _field_names(c) == set(scaling))
            values["rope_scaling"] = kind(**scaling)
        if values.get("weight_dtype"):
            values["weight_dtype"] = DType(values["weight_dtype"])
        return cls(**values)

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
            **{name: _hashable(value) for name, value in huggingface_config.items()},
            "rope_scaling": _rope_scaling(huggingface_config),
            "weight_dtype": _weight_dtype(huggingface_config),
        }
        wrong = {
            name: (getattr(self, name), theirs.get(name))
            # The length of our caches is not a property of the checkpoint.
            for name in sorted(_field_names(type(self)) - {"max_position_embeddings"})
            if getattr(self, name) != theirs.get(name)
        }
        if wrong:
            raise ValueError(f"(compiled, checkpoint) values differ: {wrong}")


def _field_names(config: type) -> set[str]:
    return {field.name for field in dataclasses.fields(config)}


def _hashable(value: Any) -> Any:
    """Lists of a JSON file as the tuples that a config has."""
    return tuple(value) if isinstance(value, list) else value


def _weight_dtype(huggingface_config: Mapping[str, Any]) -> DType | dict | None:
    """What MLX quantized projections to, or its raw settings if they are unsupported."""
    raw = huggingface_config.get("quantization")
    if raw is None:
        return None
    is_affine4 = (
        raw.get("bits") == 4
        and raw.get("group_size") == affine4.GROUP
        and raw.get("mode", "affine") == "affine"
    )
    return DType.affine4 if is_affine4 else dict(raw)


def _rope_scaling(
    huggingface_config: Mapping[str, Any],
) -> RopeScaling | dict[str, Any] | None:
    """The scaling of a ``config.json``, or its raw values if it is unsupported.

    Raw values equal none of :data:`ROPE_SCALINGS`, so the checkpoint is rejected.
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
    if kind == "yarn" and raw.get("truncate", True):
        return dict(raw)
    for scaling in ROPE_SCALINGS:
        names = _field_names(scaling)
        if kind == scaling.rope_type and raw.keys() >= names:
            return scaling(**{name: raw[name] for name in names})
    return dict(raw)
