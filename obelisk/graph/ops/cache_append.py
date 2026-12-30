"""Op implementation for cache_append."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def cache_append(
    cache: StrongTensorValueLike,
    row: StrongTensorValueLike,
    pos: StrongTensorValueLike,
) -> TensorValue:
    """Writes the key or the value of the new token of each sequence into a cache.

    The cache is updated in place. So it must be an input of the graph that no other
    operation uses, which is checked when the graph is verified. Later operations use the
    result, which stands for the cache with the new row.

    So far it can only be compiled if :func:`attention` alone uses the result, and
    ``row`` is one of the forms that are described there.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        gpu = DeviceRef.GPU()
        cache = TensorType(DType.bfloat16, [4, 128, 256], gpu)
        row = TensorType(DType.bfloat16, [4, 256], gpu)
        pos = TensorType(DType.int32, [4], gpu)
        with Graph("append", input_types=[cache, row, pos]) as graph:
            y = ops.cache_append(*graph.inputs)
            assert y.type == cache
            graph.output(y)

    Args:
        cache: The rows so far, of shape ``[batch, max_seq_len, dim]``. A batch of 1 may
            leave out the first dimension. There may be more rows than sequences: each then has
            the same number of consecutive ones, a chunk of its prompt.
        row: The new rows, of shape ``[batch, dim]``.
        pos: Where to write each of them, counted from 0: an int32 tensor of shape
            ``[batch]``.

    Returns:
        A tensor of the same type as ``cache``.

    Raises:
        GraphBuildError: If the shapes or dtypes of the operands do not fit together.
    """
    graph = Graph.current
    return graph._add_op(
        "cache_append",
        graph._native.add_cache_append,
        *map(TensorValue, (cache, row, pos)),
    )
