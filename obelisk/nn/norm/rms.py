"""Root mean square normalization."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ... import functional as F
from ...dtype import DType
from ...graph import Dim
from ...tensor import Tensor
from ..module import Module


class RMSNorm(Module[[Tensor], Tensor]):
    """Root mean square normalization over the last dimension of the input.

    It divides each row by its root mean square, without subtracting the mean, and
    multiplies the result by a learned weight. See `Root Mean Square Layer Normalization
    <https://arxiv.org/abs/1910.07467>`_, and :func:`obelisk.graph.ops.rms_norm` for the
    precision of each step.

    .. code-block:: python

        from obelisk.graph import TensorType
        from obelisk.nn import RMSNorm

        norm = RMSNorm(2048, eps=1e-6)
        x_type = TensorType(norm.dtype, ["batch", 2048], device=norm.device)
        graph = norm.trace(x_type)
        assert graph.outputs[0].type == x_type

    Args:
        dim: The size of the last dimension of the input.
        eps: A small positive number added to the mean of squares for numerical
            stability. Defaults to ``1e-6``.
        out_dtype: The dtype of the result. Defaults to that of the input. See
            :func:`obelisk.graph.ops.rms_norm`.
    """

    weight: Tensor
    """The learned scale of each element, of shape ``[dim]``."""

    eps: float
    """The number added to the mean of squares."""

    out_dtype: DType | None
    """The dtype of the result, or ``None`` for that of the input."""

    def __init__(
        self, dim: int, eps: float = 1e-6, *, out_dtype: DType | None = None
    ) -> None:
        self.weight = Tensor.declare([dim])
        self.eps = eps
        self.out_dtype = out_dtype

    @property
    def dim(self) -> Dim:
        """The size of the last dimension, over which normalization runs."""
        return self.weight.shape[0]

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the arguments of the constructor."""
        yield "dim", self.dim
        yield "eps", self.eps, 1e-6
        yield "out_dtype", self.out_dtype, None

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized by its root mean square over the last dimension."""
        return F.rms_norm(x, self.weight, self.eps, out_dtype=self.out_dtype)
