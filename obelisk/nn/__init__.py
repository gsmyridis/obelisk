"""Modules: the building blocks of models.

A :class:`Module` holds parameters and other modules, and computes its result in
``forward``. :meth:`Module.trace` turns one into a graph for the compiler.
"""

from .activation import ReLU, SiLU
from .linear import Linear
from .mlp import SwiGLU, SwiGLUBlock
from .module import Module
from .norm import RMSNorm
from .sequential import ModuleList, Sequential

__all__ = [
    "Linear",
    "Module",
    "ModuleList",
    "RMSNorm",
    "ReLU",
    "Sequential",
    "SiLU",
    "SwiGLU",
    "SwiGLUBlock",
]
