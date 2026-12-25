"""Interface of the compiler, implemented in ``compiler/py/src/lib.rs``.

Graphs, values and types are integer handles into the context that made them.
"""

from collections.abc import Sequence
from typing import Literal

type RawDim = tuple[bool, int, str | None]
"""``(is_symbolic, size, name)``."""

type RawTensorType = tuple[list[RawDim], str, Literal["cpu", "gpu"], int]
"""``(dims, dtype, device_type, device_id)``."""

class NativeLibraryError(ImportError):
    """The compiler's extension module cannot be found or loaded."""

class ObeliskError(Exception):
    """Base class of the errors that the compiler reports."""

class GraphBuildError(ObeliskError):
    """An operation cannot be added to a graph."""

class VerificationError(ObeliskError):
    """A graph is not well formed."""

class CompileError(ObeliskError):
    """A graph cannot be compiled."""

class NativeContext:
    """Owns the IR of a graph and everything compiled from it."""

    def __init__(self) -> None: ...
    def tensor_type(
        self, dims: Sequence[RawDim], dtype: str, device_kind: str, device_id: int
    ) -> int: ...
    def read_value_type(self, value_handle: int) -> RawTensorType: ...
    def create_graph(
        self,
        name: str,
        input_types: Sequence[int],
        input_names: Sequence[str | None] | None = None,
    ) -> int: ...
    def get_graph_input(self, graph_handle: int, index: int) -> int: ...
    def graph_input_names(self, graph_handle: int) -> list[str]: ...
    def add_matmul(
        self,
        graph_handle: int,
        lhs_handle: int,
        rhs_handle: int,
        result_dtype: str | None = None,
        loc_name: str | None = None,
    ) -> int: ...
    def add_unary(
        self,
        graph_handle: int,
        kind: str,
        input_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_binary(
        self,
        graph_handle: int,
        kind: str,
        lhs_handle: int,
        rhs_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_cast(
        self,
        graph_handle: int,
        input_handle: int,
        dtype: str,
        loc_name: str | None = None,
    ) -> int: ...
    def add_const(
        self,
        graph_handle: int,
        value: float,
        dtype: str,
        device_kind: str,
        device_id: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_broadcast(
        self,
        graph_handle: int,
        input_handle: int,
        type_handle: int,
        dims: Sequence[int],
        loc_name: str | None = None,
    ) -> int: ...
    def add_reduce(
        self,
        graph_handle: int,
        combiner: str,
        input_handle: int,
        dims: Sequence[int],
        loc_name: str | None = None,
    ) -> int: ...
    def set_output(self, graph_handle: int, outputs: Sequence[int]) -> None: ...
    def verify_graph(self, graph_handle: int) -> None: ...
    def print_ir(self, graph_handle: int) -> str: ...
    def parse_ir(self, ir_text: str) -> int: ...
    def compile_graph(
        self,
        graph_handle: int,
        target_stage: int,
        params: Sequence[bool],
        rewrites: tuple[bool, bool, bool],
    ) -> tuple[int, int | None, list[tuple[bool, int]]]:
        """Returns ``(graph, init_graph, main_inputs)``.

        ``main_inputs[i]`` is ``(True, r)`` if input ``i`` of the graph is result ``r``
        of the init graph, and ``(False, j)`` if it is input ``j`` of the source graph.
        """

    def trace_dir(
        self,
        graph_handle: int,
        out_dir: str,
        params: Sequence[bool],
        rewrites: tuple[bool, bool, bool],
    ) -> None: ...
    def emit_hopper_mojo(
        self,
        graph_handle: int,
        num_sms: int = 132,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_harness: bool = True,
        harness_sym_size: int = 1024,
    ) -> tuple[str, str, int, int, int, int, int, str, str]:
        """Returns the fields of :class:`~obelisk.compiler.EmittedMojo`, in order, up to
        ``runtime_source``."""
