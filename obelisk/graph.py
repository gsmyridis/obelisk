"""MAX-style core graph IR builder (`Graph`, `TensorValue`, `Stage`, `CompiledGraph`)."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from ._native import NativeContext
from .errors import GraphBuildError
from .types import DType, Device, Shape, TensorType

CURRENT_GRAPH: ContextVar[Graph | None] = ContextVar("OBELISK_CURRENT_GRAPH", default=None)


class Stage(IntEnum):
    """Compilation stages of the Obelisk pipeline (`mkg -> mkf -> mks -> mkt`)."""

    MKG = 0
    MKF = 1
    MKF_FUSED = 2
    MKS = 3
    MKT_STAGE_A = 4
    MKT_STAGE_B = 5

    @classmethod
    def parse(cls, value: Stage | str) -> Stage:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"expected Stage or str, got {type(value).__name__}")
        key = value.strip().lower().replace("-", "_")
        aliases = {
            "mkg": cls.MKG,
            "mkf": cls.MKF,
            "mkf_fused": cls.MKF_FUSED,
            "fused": cls.MKF_FUSED,
            "mks": cls.MKS,
            "scheduled": cls.MKS,
            "mkt_stage_a": cls.MKT_STAGE_A,
            "mkt_a": cls.MKT_STAGE_A,
            "mkt_stage_b": cls.MKT_STAGE_B,
            "mkt_b": cls.MKT_STAGE_B,
            "mkt": cls.MKT_STAGE_B,
        }
        if key in aliases:
            return aliases[key]
        valid = ", ".join(sorted(aliases))
        raise ValueError(f"unknown compilation stage `{value}`; expected one of: {valid}")


def current_graph() -> Graph:
    """Returns the active `Graph`, or raises `GraphBuildError` outside a graph context."""
    graph = CURRENT_GRAPH.get()
    if graph is None:
        raise GraphBuildError(
            "no active Graph; construct ops inside `with Graph(...) as g:` or `obelisk.trace(...)`"
        )
    return graph


class TensorValue:
    """An immutable SSA tensor value inside an `mkg.graph`.

    Shape, dtype, and device are read directly from the Rust `dialect-mkg` IR
    so Python never duplicates shape-inference logic.
    """

    __slots__ = ("_graph", "_handle", "_type")

    def __init__(self, graph: Graph, handle: int, tensor_type: TensorType | None = None) -> None:
        self._graph = graph
        self._handle = handle
        self._type = (
            tensor_type if tensor_type is not None else graph._native.read_value_type(handle)
        )

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def type(self) -> TensorType:
        return self._type

    @property
    def shape(self) -> Shape:
        return self._type.shape

    @property
    def dtype(self) -> DType:
        return self._type.dtype

    @property
    def device(self) -> Device:
        return self._type.device

    @property
    def rank(self) -> int:
        return self._type.rank

    def __matmul__(self, rhs: TensorValue) -> TensorValue:
        from . import ops

        return ops.matmul(self, rhs)

    def relu(self) -> TensorValue:
        from . import ops

        return ops.relu(self)

    def __repr__(self) -> str:
        return f"TensorValue({self._type})"


@dataclass(frozen=True, slots=True)
class EmittedMojo:
    """Generated Hopper (`sm_90a`) Mojo megakernel source and static CTA metrics."""

    source: str
    graph_name: str
    smem_bytes: int
    threads_per_cta: int
    register_budget_per_cta: int
    num_task_families: int
    num_event_families: int
    runtime_file_name: str
    runtime_source: str

    def write(self, path: str | Path) -> Path:
        """Writes the source to `path` and the runtime module it imports next to it."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.source, encoding="utf-8")
        out.with_name(self.runtime_file_name).write_text(self.runtime_source, encoding="utf-8")
        return out


class CompiledGraph:
    """A verified IR artifact produced by `Graph.compile(...)` or `parse_ir(...)`."""

    def __init__(
        self,
        native: NativeContext,
        handle: int,
        *,
        stage: Stage | None = None,
        name: str | None = None,
    ) -> None:
        self._native = native
        self._handle = handle
        self.stage = stage
        self.name = name

    def verify(self) -> None:
        """Runs the Rust dialect verifier on this compiled graph."""
        self._native.verify_graph(self._handle)

    def to_ir(self) -> str:
        """Returns the canonical textual `.plir` representation."""
        return self._native.print_ir(self._handle)

    def emit_mojo(
        self,
        *,
        num_sms: int = 132,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_harness: bool = True,
        harness_sym_size: int = 1024,
    ) -> EmittedMojo:
        """Emits NVIDIA Hopper (`sm_90a`) Mojo source from a Stage-B `mkt.graph`."""
        (
            source,
            graph_name,
            smem_bytes,
            threads_per_cta,
            register_budget_per_cta,
            num_task_families,
            num_event_families,
            runtime_file_name,
            runtime_source,
        ) = self._native.emit_hopper_mojo(
            self._handle,
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline,
            emit_harness=emit_harness,
            harness_sym_size=harness_sym_size,
        )
        return EmittedMojo(
            source=source,
            graph_name=graph_name,
            smem_bytes=smem_bytes,
            threads_per_cta=threads_per_cta,
            register_budget_per_cta=register_budget_per_cta,
            num_task_families=num_task_families,
            num_event_families=num_event_families,
            runtime_file_name=runtime_file_name,
            runtime_source=runtime_source,
        )

    def __str__(self) -> str:
        return self.to_ir()

    def __repr__(self) -> str:
        stage_str = self.stage.name if self.stage is not None else "PARSED"
        return f"CompiledGraph(name={self.name!r}, stage={stage_str})"


def _normalize_inputs(
    input_types: Sequence[TensorType] | Mapping[str, TensorType],
    input_names: Sequence[str | None] | None,
) -> tuple[list[TensorType], list[str | None]]:
    if isinstance(input_types, Mapping):
        if input_names is not None:
            raise GraphBuildError(
                "pass either `input_types` as a dict `{name: TensorType}` or `input_names`, not both"
            )
        names: list[str | None] = list(input_types.keys())
        types = list(input_types.values())
    else:
        types = list(input_types)
        if input_names is None:
            names = [None] * len(types)
        else:
            names = list(input_names)
            if len(names) != len(types):
                raise GraphBuildError(
                    f"`input_names` length ({len(names)}) must match `input_types` length ({len(types)})"
                )

    for i, ty in enumerate(types):
        if not isinstance(ty, TensorType):
            raise TypeError(f"input_types[{i}] must be a TensorType, got {type(ty).__name__}")
    return types, names


def _flatten_outputs(outputs: Any) -> list[TensorValue]:
    if isinstance(outputs, TensorValue):
        return [outputs]
    if isinstance(outputs, (tuple, list)):
        flat: list[TensorValue] = []
        for item in outputs:
            flat.extend(_flatten_outputs(item))
        return flat
    raise TypeError(
        f"graph outputs must be TensorValue (or tuple/list of TensorValue), got {type(outputs).__name__}"
    )


class Graph:
    """A whole-tensor `mkg.graph` backed directly by the Rust Pliron compiler.

    Supports both Modular MAX construction styles:

    1. **Context manager**:
       ```python
       with Graph("mlp", input_types={"x": x_ty, "w1": w_ty, "w2": w_ty}) as g:
           x, w1, w2 = g.inputs
           g.output(ops.relu(x @ w1) @ w2)
       ```
    2. **Callable / Module tracing**:
       ```python
       g = Graph("mlp", forward=mlp_module, input_types={"x": x_ty})
       ```
    """

    def __init__(
        self,
        name: str,
        forward: Callable[..., Any] | None = None,
        *,
        input_types: Sequence[TensorType] | Mapping[str, TensorType] = (),
        input_names: Sequence[str | None] | None = None,
    ) -> None:
        self.name = name
        self._native = NativeContext()
        self._tokens: list[Token[Graph | None]] = []
        self._name_scope: list[str] = []
        self._op_counts: dict[str, int] = {}
        self._closed = False
        self._param_bindings: dict[int, TensorValue] = {}

        user_types, user_names = _normalize_inputs(input_types, input_names)

        # If `forward` is an `nn.Module` (or exposes `_collect_bound_parameters`),
        # append its Parameter specs as explicit ungated `mkg.graph` inputs.
        param_entries: list[tuple[int, str, TensorType]] = []
        if forward is not None and hasattr(forward, "_collect_bound_parameters"):
            used_names = {n for n in user_names if n is not None}
            param_entries = forward._collect_bound_parameters(used_names)

        all_types = [*user_types, *(ty for _, _, ty in param_entries)]
        all_names: list[str | None] = [*user_names, *(pname for _, pname, _ in param_entries)]
        effective_names = all_names if any(n is not None for n in all_names) else None

        self._handle = self._native.create_graph(name, all_types, effective_names)
        all_inputs = tuple(
            TensorValue(self, self._native.get_graph_input(self._handle, i), all_types[i])
            for i in range(len(all_types))
        )

        self._user_inputs = all_inputs[: len(user_types)]
        self._inputs = all_inputs
        self._input_names = tuple(all_names)
        self._outputs: tuple[TensorValue, ...] = ()

        for offset, (param_id, _, _) in enumerate(param_entries):
            self._param_bindings[param_id] = all_inputs[len(user_types) + offset]

        if forward is not None:
            trace_cm = (
                forward._trace_scope()
                if hasattr(forward, "_trace_scope")
                else self.name_scope("")
            )
            with self, trace_cm:
                result = forward(*self._user_inputs)
                if not self._closed:
                    if result is None:
                        raise GraphBuildError(
                            "forward callable returned None without calling graph.output(...)"
                        )
                    self.output(result)

    @property
    def inputs(self) -> tuple[TensorValue, ...]:
        """All `mkg.graph` entry block inputs (user inputs followed by any bound Parameters)."""
        return self._inputs

    @property
    def user_inputs(self) -> tuple[TensorValue, ...]:
        """The explicit non-parameter inputs passed to the graph."""
        return self._user_inputs

    @property
    def input_names(self) -> tuple[str | None, ...]:
        """Entry block argument names, or `None` for unnamed inputs."""
        return self._input_names

    @property
    def outputs(self) -> tuple[TensorValue, ...]:
        """The outputs recorded by `output(...)`."""
        return self._outputs

    def __enter__(self) -> Graph:
        self._tokens.append(CURRENT_GRAPH.set(self))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        token = self._tokens.pop()
        CURRENT_GRAPH.reset(token)
        if exc_type is None:
            self.verify()

    @contextmanager
    def name_scope(self, name: str) -> Generator[None, None, None]:
        """Pushes a provenance scope segment (e.g. module attribute name) for nested ops."""
        if name:
            self._name_scope.append(name)
            try:
                yield
            finally:
                self._name_scope.pop()
        else:
            yield

    def _next_loc_name(self, op_kind: str, explicit_name: str | None) -> str:
        if explicit_name is not None:
            return ".".join([*self._name_scope, explicit_name])
        if self._name_scope:
            base = ".".join([*self._name_scope, op_kind])
            count = self._op_counts.get(base, 0) + 1
            self._op_counts[base] = count
            return base if count == 1 else f"{base}{count}"
        count = self._op_counts.get(op_kind, 0) + 1
        self._op_counts[op_kind] = count
        return f"{op_kind}{count}"

    def _check_operand(self, val: TensorValue, role: str) -> None:
        if not isinstance(val, TensorValue):
            raise TypeError(f"{role} must be a TensorValue, got {type(val).__name__}")
        if val._graph is not self:
            raise GraphBuildError(
                f"{role} belongs to graph `{val._graph.name}`, not active graph `{self.name}`"
            )

    def _check_open(self) -> None:
        if self._closed:
            raise GraphBuildError(f"graph `{self.name}` already has mkg.output set")

    def _add_matmul(
        self,
        lhs: TensorValue,
        rhs: TensorValue,
        result_dtype: DType | None,
        name: str | None,
    ) -> TensorValue:
        self._check_open()
        self._check_operand(lhs, "lhs")
        self._check_operand(rhs, "rhs")
        loc_name = self._next_loc_name("matmul", name)
        handle = self._native.add_matmul(
            self._handle, lhs._handle, rhs._handle, result_dtype, loc_name
        )
        return TensorValue(self, handle)

    def _add_relu(self, x: TensorValue, name: str | None) -> TensorValue:
        self._check_open()
        self._check_operand(x, "input")
        loc_name = self._next_loc_name("relu", name)
        handle = self._native.add_relu(self._handle, x._handle, loc_name)
        return TensorValue(self, handle)

    def output(self, *values: TensorValue | Sequence[TensorValue]) -> None:
        """Terminates the graph body with `mkg.output(...)`."""
        self._check_open()
        flat: list[TensorValue] = []
        for item in values:
            flat.extend(_flatten_outputs(item))
        for i, val in enumerate(flat):
            self._check_operand(val, f"output[{i}]")
        self._native.set_output(self._handle, [v._handle for v in flat])
        self._outputs = tuple(flat)
        self._closed = True

    def verify(self) -> None:
        """Verifies the `mkg.graph` with the Rust `dialect-mkg` verifier."""
        self._native.verify_graph(self._handle)

    def to_ir(self) -> str:
        """Returns the canonical textual `.plir` of this `mkg.graph`."""
        return self._native.print_ir(self._handle)

    def compile(self, stage: Stage | str = Stage.MKT_STAGE_B) -> CompiledGraph:
        """Non-destructively lowers this graph to `stage`, verifying every pass.

        The original `mkg.graph` is cloned in Rust before lowering, so this
        method may be called repeatedly for different stages.
        """
        resolved = Stage.parse(stage)
        compiled_handle = self._native.compile_graph(self._handle, int(resolved))
        return CompiledGraph(self._native, compiled_handle, stage=resolved, name=self.name)

    def trace(self, out_dir: str | Path) -> Path:
        """Runs the full pipeline and writes `<stage>.dot` and `<stage>.plir` to `out_dir`."""
        return self._native.trace_dir(self._handle, out_dir)

    def emit_mojo(
        self,
        *,
        num_sms: int = 132,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_harness: bool = True,
        harness_sym_size: int = 1024,
    ) -> EmittedMojo:
        """Compiles this graph to Stage-B `mkt` and emits Hopper (`sm_90a`) Mojo source."""
        return self.compile(Stage.MKT_STAGE_B).emit_mojo(
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline,
            emit_harness=emit_harness,
            harness_sym_size=harness_sym_size,
        )

    def __str__(self) -> str:
        return self.to_ir()

    def __repr__(self) -> str:
        return f"Graph(name={self.name!r}, inputs={len(self._inputs)}, outputs={len(self._outputs)})"


def parse_ir(ir_text: str) -> CompiledGraph:
    """Parses and verifies a canonical `.plir` `mkg.graph` or `mkt.graph`."""
    native = NativeContext()
    handle = native.parse_ir(ir_text)
    return CompiledGraph(native, handle)
