"""Stores buffers in the order in which kernels read them.

A kernel sums along a row of a weight as fast as memory allows if the row is contiguous, and the
compiler says for each buffer which dimension that is. The CPU and the GPU share their memory, so
an array is written where kernels read it, and rearranged on the way.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import affine4
from ..arrays import NUMPY_DTYPES
from ..dtype import DType
from ..mxfp4 import unpack
from .artifact import StoredBuffer

__all__ = ["load", "num_bytes", "store"]

_BLOCK = 32
"""Weights of 4 bits that share a scale."""


def num_bytes(buffer: StoredBuffer, dim_sizes: Mapping[str, int]) -> int:
    """Returns the size of ``buffer``.

    Args:
        buffer: The buffer.
        dim_sizes: The size of each symbolic dimension.
    """
    shape = _shape(buffer, dim_sizes)
    if not buffer.dtype.is_packed:
        return int(np.prod(shape)) * NUMPY_DTYPES[buffer.dtype].itemsize
    *stack, steps, outputs = shape
    if buffer.dtype is DType.affine4:
        return int(np.prod(stack)) * outputs * affine4.row_words(steps) * 4
    codes, scales = _row_words(steps)
    return int(np.prod(stack)) * outputs * (codes + scales) * 4


def store(
    buffer: StoredBuffer,
    array: np.ndarray,
    memory: np.ndarray,
    dim_sizes: Mapping[str, int],
) -> None:
    """Writes ``array`` to the memory of ``buffer``.

    Args:
        buffer: The buffer.
        array: Its elements, as :attr:`StoredBuffer.spec` says.
        memory: The bytes of the buffer.
        dim_sizes: The size of each symbolic dimension.
    """
    if buffer.order is not None:
        _view(buffer, memory, dim_sizes)[...] = array.transpose(buffer.order)
        return
    if buffer.dtype is DType.affine4:
        memory.view(np.uint32)[: array.size].reshape(array.shape)[...] = array
        return
    *_, steps, outputs = _shape(buffer, dim_sizes)
    codes, scales = _row_words(steps)
    rows = memory.view(np.uint32).reshape(-1, outputs, codes + scales)

    def store_matrix(matrix: np.ndarray, words: np.ndarray) -> None:
        blocks, block_scales = unpack(words)
        used = steps // _BLOCK
        matrix[:, :codes] = blocks[:, :used].reshape(outputs, -1).view("<u4")
        matrix[:, codes:].view(np.uint8)[:, :used] = block_scales[:, :used]

    # A few matrices of a stack at a time, because a model may have more weights than half the
    # memory. NumPy lets other threads run while it copies.
    with ThreadPoolExecutor(8) as pool:
        matrices = array.reshape(-1, *array.shape[-2:])
        for _ in pool.map(store_matrix, rows, matrices):
            pass


def load(
    buffer: StoredBuffer, memory: np.ndarray, dim_sizes: Mapping[str, int]
) -> np.ndarray:
    """Returns a copy of what ``memory`` holds, in the order of the graph.

    Args:
        buffer: The buffer.
        memory: Its bytes.
        dim_sizes: The size of each symbolic dimension.

    Raises:
        ValueError: If it holds 4-bit weights.
    """
    if buffer.order is None:
        raise ValueError(f"`{buffer.name}` has 4-bit weights, which are not read back")
    stored = _view(buffer, memory, dim_sizes)
    return np.ascontiguousarray(
        stored.transpose(np.argsort(buffer.order).tolist())
    ).copy()


def _view(
    buffer: StoredBuffer, memory: np.ndarray, dim_sizes: Mapping[str, int]
) -> np.ndarray:
    """The memory of a buffer as an array whose dimensions are in the order of memory."""
    assert buffer.order is not None
    shape = _shape(buffer, dim_sizes)
    dtype = NUMPY_DTYPES[buffer.dtype]
    size = int(np.prod(shape)) * dtype.itemsize
    return memory[:size].view(dtype).reshape([shape[d] for d in buffer.order])


def _shape(buffer: StoredBuffer, dim_sizes: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(d if isinstance(d, int) else dim_sizes[d] for d in buffer.shape)


def _row_words(steps: int) -> tuple[int, int]:
    """The words of codes and of scales in a row of type ``mxfp4``, as in ``packed.metal``."""
    blocks = steps // _BLOCK
    return blocks * 4, -(-blocks // 16) * 4
