"""Host code: what the emitted init and launch code, and its Python module, are made of.

- `buffers`: converts and checks device buffers.
- `model`: makes the Python module of a graph.
"""

from .buffers import (
    Buffers,
    DeferredError,
    buffer_as,
    read_as_f32,
    try_read_as_f32,
    try_write_from_f32,
    write_from_f32,
)

from .model import KernelResources, LoadedGraph, GraphProgram, TaskRecords, python_module
