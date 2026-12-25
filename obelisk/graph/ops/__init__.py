"""Operations on the values of a graph.

Each function adds to the active :class:`~obelisk.graph.Graph` and returns a
:class:`~obelisk.graph.TensorValue`. Code in a module's ``forward`` should call
:mod:`obelisk.functional`, which has the same operations for
:class:`~obelisk.tensor.Tensor`.
"""

from .argmax import argmax
from .attention import attention
from .broadcast_to import broadcast_to
from .cast import cast
from .constant import constant
from .elementwise import add, mul, relu, rsqrt, silu
from .gather import gather
from .matmul import matmul
from .reduction import sum
from .rms_norm import rms_norm
from .transpose import transpose

__all__ = [
    "add",
    "argmax",
    "attention",
    "broadcast_to",
    "cast",
    "constant",
    "gather",
    "matmul",
    "mul",
    "relu",
    "rms_norm",
    "rsqrt",
    "silu",
    "sum",
    "transpose",
]
