"""Modules: the building blocks of models.

A :class:`Module` holds parameters and other modules, and computes its result in
``forward``. :meth:`Module.trace` turns one into a graph for the compiler.
"""

from .activation import ReLU, SiLU
from .embedding import Embedding
from .expert_linear import ExpertLinear
from .linear import Linear
from .mlp import SwiGLU, SwiGLUBlock
from .module import Module
from .moe import MixtureOfExperts
from .norm import RMSNorm
from .rope import Llama3RopeScaling, RopeScaling, YarnRopeScaling, rope_tables
from .sequential import ModuleList, Sequential

__all__ = [
    "Embedding",
    "ExpertLinear",
    "Linear",
    "Llama3RopeScaling",
    "MixtureOfExperts",
    "Module",
    "ModuleList",
    "RMSNorm",
    "ReLU",
    "RopeScaling",
    "Sequential",
    "SiLU",
    "SwiGLU",
    "SwiGLUBlock",
    "YarnRopeScaling",
    "rope_tables",
]
