"""Rotary position embedding (RoPE)."""

from __future__ import annotations

import numpy as np


def rope_tables(
    max_seq_len: int, head_dim: int, theta: float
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

    Returns:
        The cosine and the sine of each angle, as float32 arrays of shape
        ``[max_seq_len, head_dim // 2]``.
    """
    frequencies = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.outer(np.arange(max_seq_len), frequencies)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
