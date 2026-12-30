"""Weights of 4 bits, in the format MXFP4.

A tensor of type :attr:`.DType.mxfp4` can only be the right operand of a product, directly or
after :func:`.functional.take`. The engine takes it as an array of 32-bit words, which hold the
codes of its elements and their scales in the order in which a kernel reads them. This module makes
that array. ``compiler/mkgen/src/extract/mxfp4.rs`` describes the order, and why it is so.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

import numpy as np

_BLOCK = 32
"""Elements with a common scale."""

_GROUP_BLOCKS = 4
"""Blocks whose codes and scales are stored together."""

_MIN_SCALE = 62
"""The smallest scale byte that kernels can decode, for a scale of ``2**-65``. ``_LHS_EXPONENT`` in
``obelisk/mojo/runtime/nvidia/mxfp4.mojo`` decides this and the largest one."""

_MAX_SCALE = 188
"""The largest scale byte that kernels can decode, for a scale of ``2**61``."""


_CODE_BITS = (
    (6, 7, 8, 15),
    (22, 23, 24, 31),
    (10, 11, 12, 19),
    (26, 27, 28, 3),
    (16, 17, 18, 25),
    (0, 1, 2, 9),
    (4, 5, 30, 13),
    (20, 21, 14, 29),
)
"""Where a stored word has the four bits of each of its 8 codes, the lowest bit first."""


def _arranged_half(first: int) -> np.ndarray:
    """What the 4 codes from ``first`` on add to a stored word, for each value of the 16 bits that
    they take one after another."""
    codes = np.arange(1 << 16, dtype=np.uint32)
    bits = [bit for code in _CODE_BITS[first : first + 4] for bit in code]
    arranged = np.zeros_like(codes)
    for i, bit in enumerate(bits):
        arranged |= (codes >> i & 1) << bit
    return arranged


def pack(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Orders the codes and scales of matrices as kernels read them. Nothing is rounded.

    The arrays are those of a HuggingFace checkpoint, where a matrix is stored as
    ``[out_dim, in_dim]``, as PyTorch does. The result is that of its transpose.

    .. code-block:: python

        import numpy as np

        from obelisk import mxfp4

        # A matrix with 256 inputs and 64 outputs.
        blocks = np.zeros([64, 8, 16], np.uint8)
        scales = np.zeros([64, 8], np.uint8)
        assert mxfp4.pack(blocks, scales).shape == (34, 64)

    Args:
        blocks: The codes, of shape ``[..., out_dim, num_blocks, 16]``. A block has 32 of them
            along the inputs, and the first of the two in a byte is in its low bits.
        scales: The scale of each block, of shape ``[..., out_dim, num_blocks]``. A byte ``s``
            stands for ``2**(s - 127)``.

    Returns:
        A ``uint32`` array of shape ``[..., 17 * ceil(num_blocks / 4), out_dim]``.

    Raises:
        ValueError: If the shapes do not fit, or a scale is not between ``2**-65`` and ``2**61``.
    """
    if blocks.shape != (*scales.shape, _BLOCK // 2):
        raise ValueError(
            f"blocks of shape {blocks.shape} do not fit scales of shape {scales.shape}"
        )
    # A block whose codes are zero is zero with any small scale.
    too_small = (scales < _MIN_SCALE) & (blocks & 0x77).any(-1)
    refused = scales[too_small | (scales > _MAX_SCALE)]
    if refused.size:
        raise ValueError(
            f"a scale byte is {refused[0]}, but only {_MIN_SCALE} to {_MAX_SCALE} are supported"
        )
    *outputs, num_blocks = scales.shape
    missing = -num_blocks % _GROUP_BLOCKS
    padding = [(0, 0)] * len(outputs) + [(0, missing)]
    blocks = np.pad(blocks, [*padding, (0, 0)])
    scales = np.pad(scales, padding)
    # The first byte of a word is the lowest, which "<" says whatever the machine.
    halves = np.ascontiguousarray(blocks).view("<u2")
    codes = _arranged_half(0)[halves[..., 0::2]] | _arranged_half(4)[halves[..., 1::2]]
    words = np.concatenate(
        [
            codes.reshape(*outputs, -1, _GROUP_BLOCKS * _BLOCK // 8),
            np.ascontiguousarray(scales.reshape(*outputs, -1, _GROUP_BLOCKS))
            .view("<u4")
            .astype(np.uint32, copy=False),
        ],
        axis=-1,
    )
    return words.reshape(*outputs, -1).swapaxes(-1, -2)
