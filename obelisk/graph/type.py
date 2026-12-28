"""Types of the values in a graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..dtype import DType
from .dim import StaticDim, SymbolicDim
from .shape import Shape, ShapeLike

if TYPE_CHECKING:
    from .._native import NativeContext, RawTensorType


@dataclass(frozen=True, repr=False)
class DeviceRef:
    """A symbolic reference to the device that holds a tensor.

    It names a device without needing one: graphs for a GPU can be built and compiled
    on a machine that has none.

    .. code-block:: python

        from obelisk.graph import DeviceRef

        assert str(DeviceRef.GPU()) == "gpu:0"
        assert str(DeviceRef.CPU(1)) == "cpu:1"
    """

    device_type: Literal["cpu", "gpu"]
    """The kind of device."""

    id: int = 0
    """Which device of that kind."""

    def __post_init__(self) -> None:
        if self.device_type not in ("cpu", "gpu"):
            raise ValueError(
                f"device type must be 'cpu' or 'gpu', got {self.device_type!r}"
            )
        if self.id < 0:
            raise ValueError(f"device id cannot be negative, got {self.id}")

    @staticmethod
    def CPU(id: int = 0) -> DeviceRef:
        """Returns a reference to CPU ``id``."""
        return DeviceRef("cpu", id)

    @staticmethod
    def GPU(id: int = 0) -> DeviceRef:
        """Returns a reference to GPU ``id``."""
        return DeviceRef("gpu", id)

    def __str__(self) -> str:
        return f"{self.device_type}:{self.id}"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class TensorType:
    """The type of a tensor: element type, shape and device.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, TensorType

        x_type = TensorType(DType.bfloat16, ["batch", 2048], device=DeviceRef.GPU())
        assert x_type.rank == 2

    Args:
        dtype: The element type.
        shape: The dimensions. An int is a static dimension and a string a symbolic
            one.
        device: The device that holds the tensor.
    """

    dtype: DType
    """The element type."""

    shape: Shape
    """The dimensions, outermost first."""

    device: DeviceRef
    """The device that holds the tensor."""

    def __init__(self, dtype: DType, shape: ShapeLike, device: DeviceRef) -> None:
        if not isinstance(device, DeviceRef):
            raise TypeError(f"device must be a DeviceRef, got {type(device).__name__}")
        object.__setattr__(self, "dtype", DType(dtype))
        object.__setattr__(self, "shape", Shape(shape))
        object.__setattr__(self, "device", device)

    @property
    def rank(self) -> int:
        """The number of dimensions."""
        return self.shape.rank

    def _to_native(self, native: NativeContext) -> int:
        """Builds this type in the compiler and returns its handle."""
        dims = [
            (False, int(dim), None)
            if isinstance(dim, StaticDim)
            else (True, 0, str(dim))
            for dim in self.shape
        ]
        device = self.device
        return native.tensor_type(dims, self.dtype.value, device.device_type, device.id)

    @classmethod
    def _from_native(cls, raw: RawTensorType) -> TensorType:
        """Converts a type that the compiler inferred."""
        dims, dtype, device_type, device_id = raw
        return cls(
            DType(dtype),
            [
                SymbolicDim(name) if name is not None else StaticDim(size)
                for _, size, name in dims
            ],
            DeviceRef(device_type, device_id),
        )
