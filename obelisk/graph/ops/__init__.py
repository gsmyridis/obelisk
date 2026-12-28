"""Operations on the values of a graph.

Each function adds to the active :class:`~obelisk.graph.Graph` and returns a
:class:`~obelisk.graph.TensorValue`. Code in a module's ``forward`` should call
:mod:`obelisk.functional`, which has the same operations for
:class:`~obelisk.tensor.Tensor`.
"""

from .argmax import argmax
from .attention import attention
from .broadcast_to import broadcast_to
from .cache_append import cache_append
from .cast import cast
from .constant import constant
from .elementwise import add, mul, relu, rsqrt, silu
from .gather import gather
from .matmul import matmul
from .reduction import sum
from .reshape import reshape
from .rms_norm import rms_norm
from .rope import rope
from .split import split
from .transpose import transpose

__all__ = [
    "add",
    "argmax",
    "attention",
    "broadcast_to",
    "cache_append",
    "cast",
    "constant",
    "gather",
    "matmul",
    "mul",
    "relu",
    "reshape",
    "rms_norm",
    "rope",
    "rsqrt",
    "silu",
    "split",
    "sum",
    "transpose",
]
