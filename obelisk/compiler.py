"""The compiler as the front end sees it: its stages, its options and lowered graphs.

:meth:`obelisk.graph.Graph.compile` lowers a graph to a :class:`Stage` for a :class:`Target`,
applying the algebraic :class:`Rewrites` on the way. The result is a :class:`LoweredGraph`, which
can be printed at any stage and turned into Mojo or Metal source at the last one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

from .artifact import BufferRole, BufferSpec, EmittedMojo, TaskFamilySpec
from .dtype import DType
from .metal.artifact import DispatchSpec, EmittedMetal, StoredBuffer

if TYPE_CHECKING:
    from ._native import NativeContext, RawBuffer, RawDim, RawDispatch, RawMetalBuffer

__all__ = [
    "LoweredGraph",
    "Rewrites",
    "Stage",
    "Target",
    "parse_ir",
]


class Target(StrEnum):
    """The GPU generation that a graph is compiled for.

    It decides tile sizes from :attr:`Stage.MKS` on, and the instructions in the Mojo source. A
    graph for an Apple GPU skips the stages after :attr:`Stage.MKF_FUSED`, and becomes Metal source.
    """

    HOPPER = "hopper"
    """NVIDIA Hopper (``sm_90a``), such as the H100."""

    BLACKWELL = "blackwell"
    """NVIDIA Blackwell for data centers (``sm_100a``), such as the B200."""

    APPLE = "apple"
    """Apple silicon from the family Apple9 on, such as the M3 and M4."""

    @property
    def last_stage(self) -> Stage:
        """The stage that source is generated from."""
        return Stage.MKF_FUSED if self is Target.APPLE else Stage.MKT_STAGE_B


MOJO_TARGETS = (Target.HOPPER, Target.BLACKWELL)
"""The targets that :meth:`LoweredGraph.emit_mojo` generates code for."""


class Stage(IntEnum):
    """The stages of the compiler, in the order a graph goes through them.

    Functions that take a stage also accept its name, such as ``"mkf_fused"``, or a
    short form of it, such as ``"fused"``.
    """

    MKG = 0
    """Whole-tensor math, as traced."""

    MKG_REWRITTEN = 1
    """After the algebraic rewrites."""

    MKF = 2
    """One kernel per operation."""

    MKF_FUSED = 3
    """After kernels are fused."""

    MKS = 4
    """Each kernel has a schedule."""

    MKT_STAGE_A = 5
    """Tasks, events and buffers, with each task still a single thread of control."""

    MKT_STAGE_B = 6
    """Each task is split into loader, consumer and storer roles."""

    @classmethod
    def parse(cls, value: Stage | str) -> Stage:
        """Returns the stage that ``value`` names.

        Raises:
            TypeError: If ``value`` is neither a stage nor a string.
            ValueError: If there is no such stage.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"expected Stage or str, got {type(value).__name__}")
        name = value.strip().lower().replace("-", "_")
        stages = {stage.name.lower(): stage for stage in cls} | {
            "rewritten": cls.MKG_REWRITTEN,
            "fused": cls.MKF_FUSED,
            "scheduled": cls.MKS,
            "mkt_a": cls.MKT_STAGE_A,
            "mkt_b": cls.MKT_STAGE_B,
            "mkt": cls.MKT_STAGE_B,
        }
        if name not in stages:
            raise ValueError(
                f"unknown compilation stage `{value}`; expected one of: "
                + ", ".join(sorted(stages))
            )
        return stages[name]


@dataclass(frozen=True, slots=True)
class Rewrites:
    """The algebraic rewrites to apply before kernels are formed.

    They change how results round, so each has its own switch.
    ``compiler/dialects/dialect-mkg/docs/AlgebraicRewrites.md`` derives them.

    .. code-block:: python

        from obelisk.compiler import Rewrites
        from obelisk.graph import TensorType
        from obelisk.nn import SwiGLUBlock

        block = SwiGLUBlock(2048, 6144)
        graph = block.trace(TensorType(block.dtype, ["B", 2048], block.device))
        fused = graph.compile("fused", rewrites=Rewrites(fold_weight_scales=False))
        assert fused.init is None  # no weight is derived
    """

    hoist_scales: bool = True
    """AR1: ``(x * s) @ W`` becomes ``(x @ W) * s`` if ``s`` has one value per row."""

    fold_weight_scales: bool = True
    """AR2: ``(x * g) @ W`` becomes ``x @ (g * W)`` for parameters ``g``, ``W``."""

    allow_f16_scale_hoist: bool = False
    """Lets AR1 apply to float16, where an input without normalization can overflow."""

    def _as_tuple(self) -> tuple[bool, bool, bool]:
        return (self.hoist_scales, self.fold_weight_scales, self.allow_f16_scale_hoist)


class LoweredGraph:
    """A graph lowered to one of the compiler's stages.

    :meth:`obelisk.graph.Graph.compile` and :func:`parse_ir` create it.
    """

    stage: Stage | None
    """The stage it was lowered to, or ``None`` if it was parsed."""

    target: Target
    """The GPU it was lowered for, and that :meth:`emit_mojo` or :meth:`emit_metal` generates code
    for."""

    name: str | None
    """The name of the graph, or ``None`` if it was parsed."""

    init: LoweredGraph | None
    """Computes the derived weights, once, before this graph first runs.

    It is ``None`` if there are none.
    """

    inputs: tuple[tuple[str, BufferRole], ...]
    """What each input holds: its name, and whether it is an input of the source graph, a
    weight, or a weight that :attr:`init` derives. It is empty if the graph was parsed."""

    def __init__(
        self,
        native: NativeContext,
        handle: int,
        *,
        target: Target,
        stage: Stage | None = None,
        name: str | None = None,
        init: LoweredGraph | None = None,
        inputs: Sequence[tuple[str, BufferRole]] = (),
    ) -> None:
        self._native = native
        self._handle = handle
        self.target = target
        self.stage = stage
        self.name = name
        self.init = init
        self.inputs = tuple(inputs)

    def verify(self) -> None:
        """Checks that the graph is well formed.

        Raises:
            VerificationError: If it is not.
        """
        self._native.verify_graph(self._handle)

    def to_ir(self) -> str:
        """Returns the graph as text."""
        return self._native.print_ir(self._handle)

    def emit_mojo(
        self,
        *,
        num_sms: int | None = None,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_checks: bool = False,
        profile: bool = False,
    ) -> EmittedMojo:
        """Generates Mojo source for :attr:`target`.

        Args:
            num_sms: The number of SMs to run on. It must not exceed what the GPU has.
                Defaults to the 132 of an H100 or the 148 of a B200.
            group_m: The height, in tiles, of the groups in which tiles are handed to
                SMs.
            emit_baseline: Whether to also generate the same math as separate kernels,
                for comparison.
            emit_checks: Whether to also generate a CPU reference and a check of the
                kernels' PTX, for tests.
            profile: Whether the megakernel records when each of its tasks runs, for
                :meth:`obelisk.engine.Model.timeline`. Recording costs time, so measure
                speed without it. It leaves out the separate kernels.

        Returns:
            The generated source and its static resource use.

        Raises:
            CompileError: If this graph is not at :attr:`Stage.MKT_STAGE_B`, or does not
                fit the hardware.
        """
        (
            source,
            graph_name,
            buffers,
            init_buffers,
            dims,
            smem_bytes,
            threads_per_cta,
            register_budget,
            families,
            events,
        ) = self._native.emit_mojo(
            self._handle,
            self.target,
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline and not profile,
            emit_checks=emit_checks,
            profile=profile,
        )
        init_inputs = self.init.inputs if self.init is not None else ()
        return EmittedMojo(
            source,
            graph_name,
            _buffer_specs(buffers, self.inputs),
            _buffer_specs(init_buffers, init_inputs),
            tuple(dims),
            smem_bytes,
            threads_per_cta,
            register_budget,
            tuple(TaskFamilySpec(*family) for family in families),
            events,
        )

    def emit_metal(self) -> EmittedMetal:
        """Generates Metal source for :attr:`Target.APPLE`.

        Returns:
            The generated source, and the dispatches that run it.

        Raises:
            CompileError: If this graph is not at :attr:`Stage.MKF_FUSED`, or has an operation
                that this target lacks.
        """
        is_weight = [
            role in (BufferRole.WEIGHT, BufferRole.DERIVED) for _, role in self.inputs
        ]
        source, graph_name, buffers, dims, init, main = self._native.emit_metal(
            self._handle, is_weight
        )
        init_inputs = self.init.inputs if self.init is not None else ()
        stored = _stored_buffers(buffers, self.inputs, init_inputs)
        specs = {b.name: b.spec for b in stored if b.role is not None}
        return EmittedMetal(
            source,
            graph_name,
            stored,
            tuple(specs[name] for name, _ in init_inputs),
            tuple(dims),
            tuple(_dispatch_spec(dispatch) for dispatch in init),
            tuple(_dispatch_spec(dispatch) for dispatch in main),
        )

    def __str__(self) -> str:
        return self.to_ir()

    def __repr__(self) -> str:
        stage = self.stage.name if self.stage is not None else "PARSED"
        return f"LoweredGraph({self.name!r}, stage={stage})"


def _buffer_specs(
    buffers: Sequence[RawBuffer], inputs: Sequence[tuple[str, BufferRole]]
) -> tuple[BufferSpec, ...]:
    """Combines what the emitter knows of each buffer with what the graph called it.

    The graph's inputs come first in ``buffers``, and its outputs follow.
    """
    specs = []
    num_outputs = 0
    for i, (dims, dtype, access) in enumerate(buffers):
        if access == "write":
            name, role = f"output_{num_outputs}", BufferRole.OUTPUT
            num_outputs += 1
        else:
            name, role = inputs[i] if inputs else (f"input_{i}", BufferRole.INPUT)
            if access == "read_write":
                role = BufferRole.STATE
        shape = tuple(_size(dim) for dim in dims)
        specs.append(BufferSpec(name, DType(dtype), shape, role))
    return tuple(specs)


def _stored_buffers(
    buffers: Sequence[RawMetalBuffer],
    inputs: Sequence[tuple[str, BufferRole]],
    init_inputs: Sequence[tuple[str, BufferRole]],
) -> tuple[StoredBuffer, ...]:
    """Combines what the emitter knows of each buffer with what the graph called it."""
    stored = []
    num_outputs = num_scratch = 0
    for content, index, is_state, dtype, dims, order in buffers:
        name: str
        role: BufferRole | None
        if content == "input":
            name, role = (
                inputs[index] if inputs else (f"input_{index}", BufferRole.INPUT)
            )
            role = BufferRole.STATE if is_state else role
        elif content == "init_input":
            name, role = init_inputs[index]
        elif content == "output":
            name, role = f"output_{num_outputs}", BufferRole.OUTPUT
            num_outputs += 1
        else:
            name, role = f"scratch_{num_scratch}", None
            num_scratch += 1
        shape = tuple(_size(dim) for dim in dims)
        layout = None if order is None else tuple(order)
        stored.append(StoredBuffer(name, DType(dtype), shape, role, layout))
    return tuple(stored)


def _dispatch_spec(raw: RawDispatch) -> DispatchSpec:
    kernel, kind, args, tasks, simdgroups, per_task, threadgroup_bytes, waits = raw
    return DispatchSpec(
        kernel,
        kind,
        tuple(buffer for buffer, _ in args),
        tuple(writes for _, writes in args),
        tuple((_size(dim), tile) for dim, tile in tasks),
        simdgroups,
        per_task,
        threadgroup_bytes,
        waits,
    )


def _size(dim: RawDim) -> int | str:
    is_symbolic, size, symbol = dim
    return symbol if is_symbolic and symbol else size


def parse_ir(ir_text: str, *, target: Target = Target.HOPPER) -> LoweredGraph:
    """Reads a graph from the text that ``to_ir`` returns, and verifies it.

    Args:
        ir_text: The text of a graph before lowering, or of one lowered to a task graph.
        target: The GPU that a task graph was lowered for.

    Returns:
        The graph. Its names and its stage are not known.

    Raises:
        VerificationError: If the text does not parse, or the graph is not well formed.
    """
    # Loads the compiler, which not every machine that imports this module has.
    from ._native import NativeContext

    native = NativeContext()
    return LoweredGraph(native, native.parse_ir(ir_text), target=target)
