"""Rotary position embedding (RoPE)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Llama3RopeScaling:
    """Slows down the slow rotations of RoPE, so that a model handles longer contexts.

    A pair of elements is judged by the number of full turns it makes within the context that
    the model was first trained for. With at most ``low_freq_factor`` turns it is slowed down
    by ``factor``, with at least ``high_freq_factor`` it is left alone, and in between the
    two are blended.

    The fields have the names that ``config.json`` uses for the type ``llama3``.
    """

    factor: float
    """What the angles of the slowest pairs are divided by."""

    low_freq_factor: float
    """The number of turns up to which a pair is slowed down fully."""

    high_freq_factor: float
    """The number of turns from which a pair is not slowed down."""

    original_max_position_embeddings: int
    """The length of the context in which the turns are counted."""


def rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    *,
    scaling: Llama3RopeScaling | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the rotations that encode positions in attention.

    `RoPE <https://arxiv.org/abs/2104.09864>`_ splits a query or key head into
    ``head_dim / 2`` pairs of elements. At position ``pos`` it rotates pair ``i`` by the
    angle ``pos * theta ** (-2 * i / head_dim)``. Pair ``i`` is elements ``i`` and
    ``i + head_dim / 2`` of the head.

    The tables are inputs of a megakernel, so these are arrays and not graph values. A model
    declares the inputs, and :func:`obelisk.functional.attention` applies the rotation.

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
        The cosine and the sine of each angle, as float32 arrays of shape
        ``[max_seq_len, head_dim // 2]``.
    """
    frequencies = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    if scaling is not None:
        turns = scaling.original_max_position_embeddings * frequencies / (2 * np.pi)
        span = scaling.high_freq_factor - scaling.low_freq_factor
        kept = np.clip((turns - scaling.low_freq_factor) / span, 0, 1)
        frequencies = frequencies * (kept + (1 - kept) / scaling.factor)
    angles = np.outer(np.arange(max_seq_len), frequencies)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
