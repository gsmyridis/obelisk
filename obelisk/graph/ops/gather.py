"""Op implementation for gather."""

from __future__ import annotations

from ..._native import NativeContext
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def gather(
    table: StrongTensorValueLike,
    indices: StrongTensorValueLike,
) -> TensorValue:
    """Gathers rows from a 2D ``table`` ``[V, D]`` indexed by 1D ``indices`` ``[B]``."""
    return Graph.current._add_op(
        "gather",
        NativeContext.add_gather,
        TensorValue(table),
        TensorValue(indices),
    )
