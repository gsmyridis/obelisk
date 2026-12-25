"""Op implementation for cast."""

from __future__ import annotations

from ..._native import NativeContext
from ...dtype import DType
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def cast(x: StrongTensorValueLike, dtype: DType) -> TensorValue:
    """Converts every element of a tensor to another dtype.

    Args:
        x: The tensor to convert.
        dtype: The dtype of the result.

    Returns:
        A tensor of the same shape. It is ``x`` itself if ``x`` already has the dtype.
    """
    x = TensorValue(x)
    dtype = DType(dtype)
    if x.dtype == dtype:
        return x
    return Graph.current._add_op("cast", NativeContext.add_cast, x, dtype.value)
