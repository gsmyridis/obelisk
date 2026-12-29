"""Op implementation for rms_norm."""

from __future__ import annotations

from ...dtype import DType
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def rms_norm(
    x: StrongTensorValueLike,
    weight: StrongTensorValueLike,
    epsilon: float,
    *,
    out_dtype: DType | None = None,
) -> TensorValue:
    """Computes root mean square normalization over the last dimension.

    The result is ``x * rsqrt(mean(x ** 2) + epsilon) * weight``. The mean and the
    scaling run in float32, and the scaled ``x`` is rounded to its own dtype before it is
    multiplied by ``weight``, as Llama and Qwen3 do.

    The compiler writes the operation out in sums and products, so that it can move the
    scale past a matrix product that follows. Another normalization can be written with
    those from the start, except on the queries and keys of :func:`attention`.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.bfloat16, ["batch", 2048], DeviceRef.GPU())
        weight_type = TensorType(DType.bfloat16, [2048], DeviceRef.GPU())
        with Graph("norm", input_types=[x_type, weight_type]) as graph:
            graph.output(ops.rms_norm(*graph.inputs, epsilon=1e-6))

    Args:
        x: The tensor to normalize. Its last dimension must be static.
        weight: The scale of each element along the last dimension, of shape ``[dim]``.
        epsilon: A small positive number added to the mean of squares, which keeps the
            result finite for a row of zeros.
        out_dtype: The dtype of the product with ``weight``, which is the result. Defaults
            to that of ``x``. With float32 the product is not rounded.

    Returns:
        A tensor with the shape of ``x``.

    Raises:
        GraphBuildError: If the last dimension of ``x`` is symbolic, if ``weight`` does not
            match it, or if ``epsilon`` is not positive.
    """
    x = TensorValue(x)
    graph = Graph.current
    return graph._add_op(
        "rms_norm",
        graph._native.add_rms_norm,
        x,
        TensorValue(weight),
        epsilon,
        (x.dtype if out_dtype is None else DType(out_dtype)).value,
    )
