"""Weights that are 4-bit integers with a scale and an offset, as MLX quantizes them.

A tensor of type :attr:`.DType.affine4` can only be the right operand of a product, directly or
after :func:`.functional.take`. An element is ``scale * q + offset`` for a code ``q`` from 0 to 15,
and 64 elements along the inputs share the scale and the offset, both ``bf16``.

The engine takes such a weight as rows of 32-bit words, one row for each output: 8 codes in each
word, the first in the lowest bits, and then a word for each 64 inputs, with the scale in its lower
half and the offset in the upper one. Both parts are padded to 16 bytes. Kernels read rows as they
are.
"""

from __future__ import annotations

import numpy as np

GROUP = 64
"""Elements with a common scale and offset."""

_CODES_PER_WORD = 8


def row_words(in_dim: int) -> int:
    """Returns the number of words in a row of ``in_dim`` elements."""
    groups = -(-in_dim // GROUP)
    return groups * (GROUP // _CODES_PER_WORD) + -(-groups // 4) * 4


def pack(codes: np.ndarray, scales: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Makes rows of the arrays that MLX stores for a matrix. Nothing is rounded.

    .. code-block:: python

        import numpy as np

        from obelisk import affine4

        # A matrix with 256 inputs and 48 outputs.
        codes = np.zeros([48, 32], np.uint32)
        scales = offsets = np.zeros([48, 4], np.uint16)
        assert affine4.pack(codes, scales, offsets).shape == (48, 36)

    Args:
        codes: The codes, 8 in each ``uint32``, of shape ``[..., out_dim, in_dim / 8]``.
        scales: The bits of the ``bf16`` scales, of shape ``[..., out_dim, in_dim / 64]``.
        offsets: Those of the offsets, which MLX calls biases.

    Returns:
        A ``uint32`` array of shape ``[..., out_dim, row_words(in_dim)]``.

    Raises:
        ValueError: If the shapes do not fit, such as for groups of another size.
    """
    *outputs, groups = scales.shape
    expected = (*outputs, groups * GROUP // _CODES_PER_WORD)
    if codes.shape != expected or offsets.shape != scales.shape:
        raise ValueError(
            f"codes of shape {codes.shape} and offsets of shape {offsets.shape} do not fit "
            f"scales of shape {scales.shape}, of which each is for {GROUP} elements"
        )
    words = np.zeros([*outputs, row_words(groups * GROUP)], np.uint32)
    words[..., : codes.shape[-1]] = codes
    # The first element is in the lower half, whatever the machine.
    factors = scales.astype(np.uint32) | offsets.astype(np.uint32) << 16
    words[..., codes.shape[-1] :][..., :groups] = factors
    return words


def dequantize(
    codes: np.ndarray, scales: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Returns the elements that the arrays of MLX stand for, as ``float32``.

    Args:
        codes: The codes of 4 bits, or of any other power of two, in ``uint32`` words.
        scales: As for :func:`pack`.
        offsets: As for :func:`pack`.

    Returns:
        An array of shape ``[..., out_dim, in_dim]``.
    """
    bits = codes.shape[-1] * 32 // (scales.shape[-1] * GROUP)
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    integers = (codes[..., None] >> shifts & (1 << bits) - 1).astype(np.float32)
    scale, offset = (
        (bf16.astype(np.uint32) << 16).view(np.float32)[..., None]
        for bf16 in (scales, offsets)
    )
    elements = integers.reshape(*scales.shape, GROUP) * scale + offset
    return elements.reshape(*scales.shape[:-1], -1)


def unpack(rows: np.ndarray, in_dim: int) -> np.ndarray:
    """Returns the elements that rows stand for, as ``float32``.

    Args:
        rows: What :func:`pack` returns.
        in_dim: The number of elements in a row.

    Returns:
        An array of shape ``[..., out_dim, in_dim]``.
    """
    groups = -(-in_dim // GROUP)
    num_codes = groups * GROUP // _CODES_PER_WORD
    factors = rows[..., num_codes : num_codes + groups]
    elements = dequantize(rows[..., :num_codes], factors & 0xFFFF, factors >> 16)
    return elements[..., :in_dim]
