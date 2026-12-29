"""Rotary position embedding (RoPE)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True, slots=True)
class Llama3RopeScaling:
    """Slows down the slow rotations of RoPE, so that a model handles longer contexts.

    A pair of elements is judged by the number of full turns it makes within the context that
    the model was first trained for. With at most ``low_freq_factor`` turns it is slowed down
    by ``factor``, with at least ``high_freq_factor`` it is left alone, and in between the
    two are blended.

    The fields have the names that ``config.json`` uses.
    """

    rope_type: ClassVar[str] = "llama3"
    """What ``config.json`` calls this scaling."""

    factor: float
    """What the angles of the slowest pairs are divided by."""

    low_freq_factor: float
    """The number of turns up to which a pair is slowed down fully."""

    high_freq_factor: float
    """The number of turns from which a pair is not slowed down."""

    original_max_position_embeddings: int
    """The length of the context in which the turns are counted."""

    @property
    def magnitude(self) -> float:
        """What the tables are multiplied by."""
        return 1.0

    def scale(self, frequencies: np.ndarray) -> np.ndarray:
        """Returns the angle per position of each pair, given the unscaled ones."""
        turns = self.original_max_position_embeddings * frequencies / (2 * np.pi)
        span = self.high_freq_factor - self.low_freq_factor
        kept = np.clip((turns - self.low_freq_factor) / span, 0, 1)
        return frequencies * (kept + (1 - kept) / self.factor)


@dataclass(frozen=True, slots=True)
class YarnRopeScaling:
    """Slows down the slow rotations of RoPE and makes queries and keys longer.

    `YaRN <https://arxiv.org/abs/2309.00071>`_ judges a pair of elements like
    :class:`Llama3RopeScaling`: with at most ``beta_slow`` turns within the original context it
    is slowed down by ``factor``, and with at least ``beta_fast`` it is left alone. In between it
    goes by the logarithm of the turns, which is linear in the position of the pair.

    The fields have the names that ``config.json`` uses. Its ``truncate`` has to be false: we
    do not round the positions where the blend starts and ends to whole pairs.
    """

    rope_type: ClassVar[str] = "yarn"
    """What ``config.json`` calls this scaling."""

    factor: float
    """What the angles of the slowest pairs are divided by. It is more than 1."""

    beta_slow: float
    """The number of turns up to which a pair is slowed down fully."""

    beta_fast: float
    """The number of turns from which a pair is not slowed down."""

    original_max_position_embeddings: int
    """The length of the context in which the turns are counted."""

    @property
    def magnitude(self) -> float:
        """What the tables are multiplied by."""
        # Both numbers were fitted by the authors of YaRN (section 3.4).
        return 0.1 * math.log(self.factor) + 1.0

    def scale(self, frequencies: np.ndarray) -> np.ndarray:
        """Returns the angle per position of each pair, given the unscaled ones."""
        turns = self.original_max_position_embeddings * frequencies / (2 * np.pi)
        span = math.log(self.beta_fast / self.beta_slow)
        kept = np.clip(np.log(turns / self.beta_slow) / span, 0, 1)
        return frequencies * (kept + (1 - kept) / self.factor)


type RopeScaling = Llama3RopeScaling | YarnRopeScaling
"""How the rotations are slowed down for contexts longer than the first training's."""


def rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    *,
    scaling: RopeScaling | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the rotations that encode positions in attention.

    `RoPE <https://arxiv.org/abs/2104.09864>`_ splits a query or key head into
    ``head_dim / 2`` pairs of elements. At position ``pos`` it rotates pair ``i`` by the
    angle ``pos * theta ** (-2 * i / head_dim)``. Pair ``i`` is elements ``i`` and
    ``i + head_dim / 2`` of the head.

    The tables are inputs of a megakernel, so these are arrays and not graph values. A model
    declares the inputs, and :func:`obelisk.functional.rope` applies the rotation.

    .. code-block:: python

        from obelisk.nn import rope_tables

        cos, sin = rope_tables(max_seq_len=4096, head_dim=128, theta=1e6)
        assert cos.shape == sin.shape == (4096, 64)

    Args:
        max_seq_len: The number of positions.
        head_dim: The size of one attention head. It is even.
        theta: The base of the angles. The larger it is, the slower the last pairs turn.
        scaling: How the slow pairs are slowed down further, if they are.

    Returns:
        The cosine and the sine of each angle, times the magnitude of ``scaling``, as float32
        arrays of shape ``[max_seq_len, head_dim // 2]``.
    """
    frequencies = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    magnitude = 1.0
    if scaling is not None:
        frequencies = scaling.scale(frequencies)
        magnitude = scaling.magnitude
    angles = np.outer(np.arange(max_seq_len), frequencies)
    cos, sin = np.cos(angles) * magnitude, np.sin(angles) * magnitude
    return cos.astype(np.float32), sin.astype(np.float32)
