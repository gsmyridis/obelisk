"""How the engines hold buffers in numpy, and check what a caller passes for them."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from .artifact import BufferSpec
from .dtype import DType

__all__ = [
    "NUMPY_DTYPES",
    "as_array",
    "check_names",
    "from_bf16",
    "shape_of",
    "to_bf16",
]

NUMPY_DTYPES = {
    DType.bool: np.dtype(np.bool_),
    DType.int8: np.dtype(np.int8),
    DType.int16: np.dtype(np.int16),
    DType.int32: np.dtype(np.int32),
    DType.int64: np.dtype(np.int64),
    DType.uint8: np.dtype(np.uint8),
    DType.uint16: np.dtype(np.uint16),
    DType.uint32: np.dtype(np.uint32),
    DType.uint64: np.dtype(np.uint64),
    DType.float16: np.dtype(np.float16),
    DType.bfloat16: np.dtype(np.uint16),
    DType.float32: np.dtype(np.float32),
    DType.float64: np.dtype(np.float64),
    DType.float8_e4m3fn: np.dtype(np.uint8),
    DType.float8_e5m2: np.dtype(np.uint8),
}
"""How each element type is held in numpy. Types that it lacks are held as their bits."""


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Returns the bits of ``x`` rounded to ``bf16``, to nearest and to even on a tie."""
    bits = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(bits: np.ndarray) -> np.ndarray:
    """Returns the ``float32`` values of the bits of ``bf16`` numbers."""
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def check_names(
    what: str,
    given: Collection[str],
    required: Collection[str],
    allowed: Collection[str],
) -> None:
    """Checks the keys of a mapping that a caller passed as ``what``.

    Args:
        what: The name of the argument, for the error.
        given: Its keys.
        required: Keys that it must have.
        allowed: Keys that it may have.

    Raises:
        KeyError: If a key is missing or unknown.
    """
    if missing := set(required) - set(given):
        raise KeyError(f"{what} is missing {sorted(missing)}")
    if unknown := set(given) - set(allowed):
        raise KeyError(f"{what} names nothing in the graph: {sorted(unknown)}")


def shape_of(spec: BufferSpec, dim_sizes: Mapping[str, int]) -> tuple[int, ...]:
    """Returns the shape of a buffer.

    Args:
        spec: The buffer.
        dim_sizes: The size of each symbolic dimension.
    """
    return tuple(d if isinstance(d, int) else dim_sizes[d] for d in spec.shape)


def as_array(spec: BufferSpec, value: Any, dim_sizes: Mapping[str, int]) -> np.ndarray:
    """Returns ``value`` as an array, without copying one.

    Args:
        spec: The buffer that it is for.
        value: An array, or what numpy makes one of.
        dim_sizes: The size of each symbolic dimension.

    Raises:
        ValueError: If it does not have the type of ``spec``.
    """
    array = np.asarray(value)
    dtype, shape = NUMPY_DTYPES[spec.dtype], shape_of(spec, dim_sizes)
    if array.dtype != dtype or array.shape != shape:
        raise ValueError(
            f"`{spec.name}` takes a {dtype} array of shape {shape}, "
            f"got {array.dtype} of shape {array.shape}"
        )
    return array
