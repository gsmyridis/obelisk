"""Scoped values for :class:`~contextvars.ContextVar`."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar


@contextmanager
def contextvar_context[T](var: ContextVar[T], value: T) -> Generator[T]:
    """Sets ``var`` to ``value`` inside the block and restores it afterwards."""
    token = var.set(value)
    try:
        yield value
    finally:
        var.reset(token)
