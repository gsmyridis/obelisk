"""Element types of tensors."""

from __future__ import annotations

from enum import Enum


class DType(str, Enum):
    """The element type of a tensor.

    Each value is the keyword that the compiler's IR prints for the type, so
    ``DType("bf16")`` is :attr:`DType.bfloat16`.
    """

    bool = "bool"
    int8 = "si8"
    int16 = "si16"
    int32 = "si32"
    int64 = "si64"
    uint8 = "ui8"
    uint16 = "ui16"
    uint32 = "ui32"
    uint64 = "ui64"
    float16 = "f16"
    bfloat16 = "bf16"
    float32 = "f32"
    float64 = "f64"
    float8_e4m3fn = "f8E4M3FN"
    float8_e5m2 = "f8E5M2"

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"DType.{self.name}"
