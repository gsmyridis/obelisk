"""Op implementation for argmax."""

from __future__ import annotations

from ..._native import NativeContext
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def argmax(input: StrongTensorValueLike) -> TensorValue:
    """Returns the ``int32`` index of the maximum value in each row of a 2D tensor."""
    return Graph.current._add_op(
        "argmax",
        NativeContext.add_argmax,
        TensorValue(input),
    )
