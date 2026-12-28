"""Op implementation for gather."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def gather(table: StrongTensorValueLike, indices: StrongTensorValueLike) -> TensorValue:
    """Selects rows of a table by their index, such as the embeddings of tokens.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        table_type = TensorType(DType.bfloat16, [1024, 256], DeviceRef.GPU())
        indices_type = TensorType(DType.int32, [4], DeviceRef.GPU())
        with Graph("embed", input_types=[table_type, indices_type]) as graph:
            rows = ops.gather(*graph.inputs)
            assert rows.shape == [4, 256]
            graph.output(rows)

    Args:
        table: The rows to select from, of shape ``[num_rows, dim]``.
        indices: The index of each row to select, of shape ``[count]``. Its dtype is a
            32-bit or 64-bit integer.

    Returns:
        A tensor of shape ``[count, dim]`` with the dtype of ``table``.

    Raises:
        GraphBuildError: If an operand has the wrong rank, or ``indices`` the wrong dtype.
    """
    graph = Graph.current
    return graph._add_op(
        "gather", graph._native.add_gather, TensorValue(table), TensorValue(indices)
    )
