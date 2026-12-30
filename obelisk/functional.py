"""Operations on tensors.

Import the module as ``F`` and call it from ``forward``:

.. code-block:: python

    from obelisk import functional as F
    from obelisk.nn import Linear, Module
    from obelisk.tensor import Tensor

    class MLP(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            self.up = Linear(1024, 4096)
            self.down = Linear(4096, 1024)

        def forward(self, x: Tensor) -> Tensor:
            return self.down(F.relu(self.up(x)))

The operators of :class:`~obelisk.tensor.Tensor` call these functions: ``a @ b`` is
``F.matmul(a, b)``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

from .dtype import DType
from .graph import DeviceRef, StrongTensorValueLike, TensorValue, ops
from .tensor import Tensor, defaults

__all__ = [
    "add",
    "argmax",
    "attention",
    "broadcast_to",
    "cache_append",
    "cast",
    "constant",
    "functional",
    "gated_delta",
    "gather",
    "matmul",
    "max",
    "min",
    "mul",
    "relu",
    "reshape",
    "rms_norm",
    "rope",
    "rsqrt",
    "sigmoid",
    "silu",
    "split",
    "sum",
    "take",
    "top_k_softmax",
    "transpose",
    "vecmat",
]


def functional[**P](op: Callable[P, TensorValue]) -> Callable[P, Tensor]:
    """Turns an operation on graph values into one that returns a :class:`Tensor`.

    Operations in :mod:`obelisk.graph.ops` already accept a :class:`Tensor` wherever
    they accept a value, so only the result needs wrapping.

    .. code-block:: python

        from obelisk.functional import functional
        from obelisk.graph import StrongTensorValueLike, TensorValue, ops

        @functional
        def square(x: StrongTensorValueLike) -> TensorValue:
            return ops.mul(x, x)

    Args:
        op: A function that builds part of a graph and returns its result.

    Returns:
        A function with the same parameters.
    """

    @functools.wraps(op)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> Tensor:
        return Tensor.from_graph_value(op(*args, **kwargs))

    return wrapped


add = functional(ops.add)
argmax = functional(ops.argmax)
attention = functional(ops.attention)
broadcast_to = functional(ops.broadcast_to)
cache_append = functional(ops.cache_append)
cast = functional(ops.cast)
gated_delta = functional(ops.gated_delta)
gather = functional(ops.gather)
matmul = functional(ops.matmul)
max = functional(ops.max)
min = functional(ops.min)
mul = functional(ops.mul)
relu = functional(ops.relu)
reshape = functional(ops.reshape)
rms_norm = functional(ops.rms_norm)
rope = functional(ops.rope)
rsqrt = functional(ops.rsqrt)
sigmoid = functional(ops.sigmoid)
silu = functional(ops.silu)
sum = functional(ops.sum)
take = functional(ops.take)
transpose = functional(ops.transpose)
vecmat = functional(ops.vecmat)


def split(
    x: StrongTensorValueLike, split_sizes: Sequence[int], axis: int = -1
) -> list[Tensor]:
    """Cuts a tensor into parts. See :func:`obelisk.graph.ops.split`."""
    return [Tensor.from_graph_value(part) for part in ops.split(x, split_sizes, axis)]


def top_k_softmax(x: StrongTensorValueLike, k: int) -> tuple[Tensor, Tensor]:
    """Finds the ``k`` largest elements of each row, and the softmax over only those.

    See :func:`obelisk.graph.ops.top_k_softmax`.
    """
    probs, indices = ops.top_k_softmax(x, k)
    return Tensor.from_graph_value(probs), Tensor.from_graph_value(indices)


def constant(
    value: float, dtype: DType | None = None, device: DeviceRef | None = None
) -> Tensor:
    """Creates a rank-0 tensor that holds a number.

    Args:
        value: The number.
        dtype: The dtype. Defaults to the one that
            :func:`~obelisk.tensor.default_dtype` sets.
        device: The device. Defaults to the one that
            :func:`~obelisk.tensor.default_device` sets.

    Returns:
        A tensor of shape ``[]``.
    """
    return Tensor.from_graph_value(ops.constant(value, *defaults(dtype, device)))
