"""Exceptions raised by the front end and the compiler behind it.

They are defined here and not in the compiler, which raises them too, so that importing the
front end does not load the compiler.
"""

from __future__ import annotations

__all__ = [
    "CompileError",
    "GraphBuildError",
    "NativeLibraryError",
    "ObeliskError",
    "VerificationError",
]


class ObeliskError(Exception):
    """Base class of the errors that a graph can cause."""


class GraphBuildError(ObeliskError):
    """An operation cannot be added to a graph, for example because the types of its
    operands do not fit together."""


class VerificationError(ObeliskError):
    """A graph is not well formed, for example because it has no outputs."""


class CompileError(ObeliskError):
    """A graph is well formed, but the compiler cannot lower it or generate code for it."""


class NativeLibraryError(ImportError):
    """The compiler's extension module cannot be found or loaded."""
