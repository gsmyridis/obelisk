"""Value types mirroring `common` and `dialect-mkg` (`DType`, `Device`, `Dim`, `TensorType`)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Literal, TypeAlias


class DType(str, Enum):
    """Element type of a tensor.

    Values match the exact canonical keywords in `compiler/dialects/common/src/dtype.rs`.
    """

    BOOL = "bool"
    SI8 = "si8"
    SI16 = "si16"
    SI32 = "si32"
    SI64 = "si64"
    UI8 = "ui8"
    UI16 = "ui16"
    UI32 = "ui32"
    UI64 = "ui64"
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    F64 = "f64"
    F8E4M3FN = "f8E4M3FN"
    F8E5M2 = "f8E5M2"

    # PyTorch / MAX ergonomic aliases (Enum members with identical values alias cleanly).
    bool_ = "bool"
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

    @property
    def keyword(self) -> str:
        """Canonical IR keyword (e.g. ``'f16'``, ``'bf16'``)."""
        return self.value

    @classmethod
    def parse(cls, value: DType | str) -> DType:
        """Normalizes a ``DType`` or canonical/alias string into a ``DType``."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"expected DType or str, got {type(value).__name__}")
        try:
            return cls(value)
        except ValueError:
            pass
        alias = getattr(cls, value, None)
        if isinstance(alias, cls):
            return alias
        raise ValueError(f"unknown dtype `{value}`")

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Device:
    """Device a tensor lives on (`cpu:<id>` or `gpu:<id>`)."""

    kind: Literal["cpu", "gpu"]
    id: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("cpu", "gpu"):
            raise ValueError(f"unknown device kind `{self.kind}`; expected 'cpu' or 'gpu'")
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 0:
            raise ValueError(f"device id must be a non-negative int, got {self.id!r}")

    @classmethod
    def gpu(cls, id: int = 0) -> Device:
        return cls("gpu", id)

    @classmethod
    def cpu(cls, id: int = 0) -> Device:
        return cls("cpu", id)

    @classmethod
    def parse(cls, value: Device | str) -> Device:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"expected Device or str, got {type(value).__name__}")
        parts = value.strip().split(":")
        if len(parts) == 1 and parts[0] in ("cpu", "gpu"):
            return cls(parts[0], 0)  # type: ignore[arg-type]
        if len(parts) == 2 and parts[0] in ("cpu", "gpu") and parts[1].isdigit():
            return cls(parts[0], int(parts[1]))  # type: ignore[arg-type]
        raise ValueError(f"invalid device specification `{value}`; expected e.g. 'gpu:0' or 'cpu:0'")

    def __str__(self) -> str:
        return f"{self.kind}:{self.id}"


@dataclass(frozen=True)
class StaticDim:
    """A tensor dimension with a compile-time integer extent."""

    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise TypeError(f"StaticDim requires an int, got {type(self.value).__name__}")
        if self.value < 0:
            raise ValueError(f"dimension must be non-negative, got {self.value}")

    def __int__(self) -> int:
        return self.value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, StaticDim):
            return self.value == other.value
        if isinstance(other, int) and not isinstance(other, bool):
            return self.value == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.value)

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"StaticDim({self.value})"


@dataclass(frozen=True)
class SymbolicDim:
    """A named symbolic tensor dimension (e.g. ``B``, ``seq``).

    Equal symbol names denote equal runtime sizes; every symbol used inside an
    `mkg.graph` must be bound by at least one graph input.
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"SymbolicDim name must be a non-empty string, got {self.name!r}")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SymbolicDim):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.name)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"SymbolicDim({self.name!r})"


DimValue: TypeAlias = StaticDim | SymbolicDim
DimLike: TypeAlias = int | str | StaticDim | SymbolicDim
Shape: TypeAlias = tuple[DimValue, ...]
ShapeLike: TypeAlias = Iterable[DimLike]


def Dim(value: DimLike) -> DimValue:
    """Normalizes an ``int``, ``str``, or existing dim into ``StaticDim`` / ``SymbolicDim``."""
    if isinstance(value, (StaticDim, SymbolicDim)):
        return value
    if isinstance(value, bool):
        raise TypeError("dimension cannot be a bool")
    if isinstance(value, int):
        return StaticDim(value)
    if isinstance(value, str):
        return SymbolicDim(value)
    raise TypeError(f"expected int, str, StaticDim, or SymbolicDim; got {type(value).__name__}")


@dataclass(frozen=True)
class TensorType:
    """Type of an immutable, always-ranked `mkg.tensor` value."""

    dtype: DType
    shape: Shape
    device: Device = Device("gpu", 0)

    def __init__(
        self,
        dtype: DType | str,
        shape: ShapeLike,
        device: Device | str = Device("gpu", 0),
    ) -> None:
        object.__setattr__(self, "dtype", DType.parse(dtype))
        object.__setattr__(self, "shape", tuple(Dim(d) for d in shape))
        object.__setattr__(self, "device", Device.parse(device))

    @property
    def rank(self) -> int:
        return len(self.shape)

    def __str__(self) -> str:
        dims = ", ".join(str(d) for d in self.shape)
        return f"mkg.tensor <[{dims}], {self.dtype.keyword}, {self.device}>"
