"""Functional tensor ops lowering directly to `dialect-mkg`."""

from __future__ import annotations

from .graph import TensorValue, current_graph
from .types import DType


def matmul(
    lhs: TensorValue,
    rhs: TensorValue,
    *,
    dtype: DType | str | None = None,
    name: str | None = None,
) -> TensorValue:
    """Matrix product `lhs @ rhs` with batch broadcasting (`mkg.matmul`).

    Args:
        lhs: Left tensor operand (rank >= 1).
        rhs: Right tensor operand (rank >= 1).
        dtype: Explicit result `DType` (e.g. `DType.F32` for `bf16 @ bf16 -> f32`).
            Defaults to `lhs.dtype` when omitted.
        name: Optional provenance label recorded on the IR op's `Location::Named`.
    """
    graph = current_graph()
    result_dtype = DType.parse(dtype) if dtype is not None else None
    return graph._add_matmul(lhs, rhs, result_dtype, name)


def relu(x: TensorValue, *, name: str | None = None) -> TensorValue:
    """Elementwise rectified linear unit `max(x, 0)` (`mkg.relu`)."""
    graph = current_graph()
    return graph._add_relu(x, name)
