"""Op implementation for rms_norm."""

from __future__ import annotations

from ...dtype import DType
from ..value import StrongTensorValueLike, TensorValue
from .broadcast_to import broadcast_to
from .cast import cast
from .elementwise import rsqrt
from .reduction import sum


def rms_norm(
    input: StrongTensorValueLike, weight: StrongTensorValueLike, epsilon: float
) -> TensorValue:
    """Computes root mean square normalization over the last dimension.

    The result is ``input * rsqrt(mean(input ** 2) + epsilon) * weight``. The mean and
    the scaling run in float32, and the scaled input is rounded to the dtype of
    ``input`` before it is multiplied by ``weight``, as Llama and Qwen3 do.

    This adds the individual operations to the graph rather than a single one, so that
    the compiler can move the scale past a matrix product that follows.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.bfloat16, ["batch", 2048], DeviceRef.GPU())
        weight_type = TensorType(DType.bfloat16, [2048], DeviceRef.GPU())
        with Graph("norm", input_types=[x_type, weight_type]) as graph:
            graph.output(ops.rms_norm(*graph.inputs, epsilon=1e-6))

    Args:
        input: The tensor to normalize. Its last dimension must be static.
        weight: The scale of each element along the last dimension, of shape ``[dim]``.
        epsilon: A small positive number added to the mean of squares, which keeps the
            result finite for a row of zeros.

    Returns:
        A tensor of the same type as ``input``.

    Raises:
        TypeError: If the last dimension of ``input`` is symbolic.
        GraphBuildError: If ``weight`` does not match it.
    """
    x = TensorValue(input)
    wide = cast(x, DType.float32)
    mean_square = sum(wide * wide) * (1.0 / int(x.shape[-1]))
    inv_rms = rsqrt(mean_square + epsilon)
    per_row = broadcast_to(inv_rms, x.shape, dims=range(x.rank - 1))
    return cast(wide * per_row, x.dtype) * weight
