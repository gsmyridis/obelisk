"""Op implementation for constant."""

from __future__ import annotations

from ..._native import NativeContext
from ...dtype import DType
from ..graph import Graph
from ..type import DeviceRef
from ..value import TensorValue


def constant(value: float, dtype: DType, device: DeviceRef) -> TensorValue:
    """Creates a rank-0 tensor that holds a number.

    Arithmetic operators do this for a plain number, as in ``x * 2.0``.

    Args:
        value: The number.
        dtype: The dtype of the tensor.
        device: The device of the tensor.

    Returns:
        A tensor of shape ``[]``.
    """
    return Graph.current._add_op(
        "const",
        NativeContext.add_const,
        float(value),
        DType(dtype).value,
        device.device_type,
        device.id,
    )
