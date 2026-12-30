"""Interface of the compiler, implemented in ``compiler/py``.

Graphs, values and types are integer handles into the context that made them. Its functions
raise the exceptions of :mod:`obelisk.errors`.

Each ``add_*`` function appends one operation to a graph and returns the handle of its result.
``loc_name`` is what printed IR calls the operation.
"""

from collections.abc import Sequence
from typing import Literal

type RawDim = tuple[bool, int, str | None]
"""``(is_symbolic, size, name)``."""

type RawTensorType = tuple[list[RawDim], str, Literal["cpu", "gpu"], int]
"""``(dims, dtype, device_type, device_id)``."""

type RawMetalBuffer = tuple[
    Literal["input", "output", "init_input", "scratch"],
    int,
    bool,
    str,
    list[RawDim],
    list[int] | None,
]
"""The content, which input, whether it is state, the element type, the shape, and the order of
the dimensions in memory, or ``None`` for rows of 4-bit weights."""

type RawDispatch = tuple[
    int, str, list[tuple[int, bool]], list[tuple[RawDim, int]], int, bool, int, bool
]
"""The fields of :class:`obelisk.metal.artifact.DispatchSpec`, with a buffer and whether it is
written for each argument."""

type RawBuffer = tuple[list[RawDim], str, Literal["read", "write", "read_write"]]
"""``(dims, dtype, access)`` of a buffer that the megakernel's caller provides."""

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
    def add_vecmat(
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
    def add_transpose(
        self,
        graph_handle: int,
        input_handle: int,
        perm: Sequence[int],
        loc_name: str | None = None,
    ) -> int: ...
    def add_gather(
        self,
        graph_handle: int,
        table_handle: int,
        indices_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_take(
        self,
        graph_handle: int,
        input_handle: int,
        indices_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_slice(
        self,
        graph_handle: int,
        input_handle: int,
        dim: int,
        start: int,
        size: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_reshape(
        self,
        graph_handle: int,
        input_handle: int,
        type_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_rms_norm(
        self,
        graph_handle: int,
        input_handle: int,
        gain_handle: int,
        eps: float,
        dtype: str,
        loc_name: str | None = None,
    ) -> int: ...
    def add_rope(
        self,
        graph_handle: int,
        input_handle: int,
        cos_handle: int,
        sin_handle: int,
        pos_handle: int,
        dtype: str,
        loc_name: str | None = None,
    ) -> int: ...
    def add_cache_append(
        self,
        graph_handle: int,
        cache_handle: int,
        row_handle: int,
        pos_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_attention(
        self,
        graph_handle: int,
        q_handle: int,
        k_handle: int,
        v_handle: int,
        pos_handle: int,
        sinks_handle: int | None,
        scale: float,
        sliding_window: int | None,
        loc_name: str | None = None,
    ) -> int: ...
    def add_gated_delta(
        self,
        graph_handle: int,
        projections_handle: int,
        conv_handle: int,
        history_handle: int,
        state_handle: int,
        decay_log_handle: int,
        decay_bias_handle: int,
        gain_handle: int,
        pos_handle: int,
        eps: float,
        loc_name: str | None = None,
    ) -> int: ...
    def add_argmax(
        self,
        graph_handle: int,
        input_handle: int,
        loc_name: str | None = None,
    ) -> int: ...
    def add_top_k_softmax(
        self,
        graph_handle: int,
        input_handle: int,
        k: int,
        loc_name: str | None = None,
    ) -> tuple[int, int]: ...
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
        target: str,
    ) -> tuple[int, int | None, list[tuple[bool, int]]]:
        """Returns ``(graph, init_graph, main_inputs)``.

        ``params[i]`` says whether input ``i`` of the graph is a parameter. ``rewrites`` holds
        the fields of :class:`~obelisk.compiler.Rewrites`, in order. ``target`` is the value of a
        :class:`~obelisk.compiler.Target`.

        ``main_inputs[i]`` is ``(True, r)`` if input ``i`` of the compiled graph is result
        ``r`` of the init graph, and ``(False, j)`` if it is input ``j`` of the source graph.
        """

    def trace_dir(
        self,
        graph_handle: int,
        out_dir: str,
        params: Sequence[bool],
        rewrites: tuple[bool, bool, bool],
        target: str,
    ) -> None:
        """Writes the graph to ``out_dir`` after each stage, as text and as a diagram."""

    def emit_metal(
        self, graph_handle: int, is_weight: Sequence[bool]
    ) -> tuple[
        str, str, list[RawMetalBuffer], list[str], list[RawDispatch], list[RawDispatch]
    ]:
        """Returns the source, the name of the graph, its buffers, its symbolic dimensions, and the
        dispatches of the init graph and of the graph."""

    def emit_mojo(
        self,
        graph_handle: int,
        target: str,
        num_sms: int | None = None,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_checks: bool = False,
        profile: bool = False,
    ) -> tuple[
        str,
        str,
        list[RawBuffer],
        list[RawBuffer],
        list[str],
        int,
        int,
        int,
        list[tuple[str, str, int, int | None]],
        int,
    ]:
        """Returns the fields of :class:`~obelisk.artifact.EmittedMojo`, in order."""
