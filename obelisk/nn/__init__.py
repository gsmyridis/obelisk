"""Modules: the building blocks of models.

A :class:`Module` holds parameters and other modules, and computes its result in
``forward``. :meth:`Module.trace` turns one into a graph for the compiler.
"""

from .activation import ReLU, SiLU
from .embedding import Embedding
from .linear import Linear
from .mlp import SwiGLU, SwiGLUBlock
from .module import Module
from .norm import RMSNorm
from .rope import rope_tables
from .sequential import ModuleList, Sequential

__all__ = [
    "Embedding",
    "Linear",
    "Module",
    "ModuleList",
    "RMSNorm",
    "ReLU",
    "Sequential",
    "SiLU",
    "SwiGLU",
    "SwiGLUBlock",
    "rope_tables",
]
