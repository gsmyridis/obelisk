"""Op implementation for transpose."""

from __future__ import annotations

from collections.abc import Sequence

from ..._native import NativeContext
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def transpose(
    input: StrongTensorValueLike,
    perm: Sequence[int] = (1, 0),
) -> TensorValue:
    """Permutes the dimensions of ``input`` according to ``perm``."""
    return Graph.current._add_op(
        "transpose",
        NativeContext.add_transpose,
        TensorValue(input),
        list(perm),
    )
