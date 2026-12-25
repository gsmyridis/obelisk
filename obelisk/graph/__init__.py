"""Graphs of whole-tensor math: the compiler's input.

A :class:`Graph` is a function over symbolic :class:`TensorValue` objects, built by
calling the operations in :mod:`obelisk.graph.ops` while it is active.
"""

from . import ops
from .dim import Dim, DimLike, StaticDim, SymbolicDim
from .graph import Graph
from .shape import Shape, ShapeLike
from .type import DeviceRef, TensorType
from .value import HasTensorValue, StrongTensorValueLike, TensorValue, TensorValueLike

__all__ = [
    "DeviceRef",
    "Dim",
    "DimLike",
    "Graph",
    "HasTensorValue",
    "Shape",
    "ShapeLike",
    "StaticDim",
    "StrongTensorValueLike",
    "SymbolicDim",
    "TensorType",
    "TensorValue",
    "TensorValueLike",
    "ops",
]
