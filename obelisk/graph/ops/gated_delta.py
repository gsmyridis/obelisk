"""Op implementation for gated_delta."""

from __future__ import annotations

from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def gated_delta(
    projections: StrongTensorValueLike,
    conv: StrongTensorValueLike,
    history: StrongTensorValueLike,
    state: StrongTensorValueLike,
    decay_log: StrongTensorValueLike,
    decay_bias: StrongTensorValueLike,
    pos: StrongTensorValueLike,
    *,
    eps: float,
) -> TensorValue:
    """Computes the recurrence of a `Gated DeltaNet <https://arxiv.org/abs/2412.06464>`_.

    Each head remembers the tokens so far in a matrix from keys to values, of a size that does
    not grow. A new token scales the matrix down, stores its value under its key, and reads what is
    stored under its query. In a `gated DeltaProduct <https://arxiv.org/abs/2502.10297>`_ a token
    stores several values, one after the other. What is read is usually normalized next.

    ``history`` and ``state`` are updated in place. So they must be inputs of the graph that no
    other operation uses, which is checked when the graph is verified. A token at position 0 finds
    them empty, whatever they hold. So far only Apple GPUs have a kernel for this.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        def gpu(*shape, dtype=DType.bfloat16):
            return TensorType(dtype, shape, DeviceRef.GPU())

        batch, key_heads, heads, dim = 4, 2, 6, 128
        mixed = (2 * key_heads + heads) * dim
        types = [
            gpu(batch, mixed + 2 * heads),
            gpu(mixed, 4),
            gpu(batch, 3, mixed),
            gpu(batch, heads, dim, dim, dtype=DType.float32),
            gpu(heads),
            gpu(heads),
            gpu(batch, dtype=DType.int32),
        ]
        with Graph("remember", types) as graph:
            y = ops.gated_delta(*graph.inputs, eps=1e-6)
            assert y.shape == [batch, heads * dim]
            graph.output(y)

    Args:
        projections: For each new token its queries, keys, values, and for each head how much of the
            value is stored, before a sigmoid, and how fast the head forgets. Consecutive heads
            share a query and a key. With several values, first come all keys, then all values,
            and then how much of each is stored. The sizes tell how many there are.
        conv: The filter that each column of queries, keys and values is convolved with, over a few
            tokens that end with the new one: ``[columns, tokens]``.
        history: These columns of the last ``tokens - 1`` tokens: ``[batch, tokens - 1, columns]``.
            As for :func:`cache_append`, there may be more rows than sequences, and a single
            sequence may leave out the first dimension.
        state: The matrices, of shape ``[batch, heads, value_dim, key_dim]`` in float32.
        decay_log: The logarithm of how fast each head forgets.
        decay_bias: What is added to what the token says about that.
        pos: The position of each new token, counted from 0: an int32 tensor of shape ``[batch]``.
        eps: What is added to the sums of squares that queries and keys are normalized by.

    Returns:
        A tensor of shape ``[batch, heads * value_dim]`` with the dtype of ``projections``.

    Raises:
        GraphBuildError: If the shapes or dtypes of the operands do not fit together.
    """
    graph = Graph.current
    operands = (
        projections,
        conv,
        history,
        state,
        decay_log,
        decay_bias,
        pos,
    )
    return graph._add_op(
        "gated_delta",
        graph._native.add_gated_delta,
        *map(TensorValue, operands),
        eps,
    )
