"""Compilation stages, rewrites, and what the compiler produces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from ._native import NativeContext

__all__ = ["CompiledGraph", "EmittedMojo", "Rewrites", "Stage", "parse_ir"]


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
            ValueError: If there is no such stage.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"expected Stage or str, got {type(value).__name__}")
        key = value.strip().lower().replace("-", "_")
        aliases = {
            "mkg": cls.MKG,
            "mkg_rewritten": cls.MKG_REWRITTEN,
            "rewritten": cls.MKG_REWRITTEN,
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
        raise ValueError(
            f"unknown compilation stage `{value}`; expected one of: {valid}"
        )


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


@dataclass(frozen=True, slots=True)
class EmittedMojo:
    """Mojo source for NVIDIA Hopper (``sm_90a``), and its static resource use."""

    source: str
    """The source of the megakernel, its launcher and, optionally, a benchmark."""

    graph_name: str
    """The name of the graph, which the generated functions are named after."""

    smem_bytes: int
    """The shared memory that the megakernel uses on each SM."""

    threads_per_cta: int
    """The threads that it runs on each SM."""

    register_budget_per_cta: int
    """The registers that its roles may use together on each SM."""

    num_task_families: int
    """The number of task families, one per kernel."""

    num_event_families: int
    """The number of event families, which order tasks across SMs."""

    runtime_file_name: str
    """The file name under which ``source`` imports ``runtime_source``."""

    runtime_source: str
    """The source of the runtime module."""

    input_names: tuple[str, ...] = ()
    """What each buffer argument ``buf_i`` of the launcher holds.

    A name like ``mlp_init.out_0`` is a derived weight: result 0 of ``run_mlp_init``.
    """

    init_input_names: tuple[str, ...] = ()
    """The parameters that ``run_<graph>_init`` takes. Call it once they are loaded."""

    def write(self, path: str | Path) -> Path:
        """Writes the source to ``path`` and the runtime module next to it.

        Args:
            path: The file to write. Missing directories are created.

        Returns:
            ``path`` as a path.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.source, encoding="utf-8")
        out.with_name(self.runtime_file_name).write_text(
            self.runtime_source, encoding="utf-8"
        )
        return out


class CompiledGraph:
    """A graph lowered to one of the compiler's stages.

    :meth:`obelisk.graph.Graph.compile` and :func:`parse_ir` create it.
    """

    stage: Stage | None
    """The stage it was lowered to, or ``None`` if it was parsed."""

    name: str | None
    """The name of the graph, or ``None`` if it was parsed."""

    init: CompiledGraph | None
    """Computes the derived weights, once, before this graph first runs.

    It is ``None`` if there are none.
    """

    input_names: tuple[str, ...]
    """What each input holds. See :attr:`EmittedMojo.input_names`."""

    def __init__(
        self,
        native: NativeContext,
        handle: int,
        *,
        stage: Stage | None = None,
        name: str | None = None,
        init: CompiledGraph | None = None,
        input_names: Sequence[str] = (),
    ) -> None:
        self._native = native
        self._handle = handle
        self.stage = stage
        self.name = name
        self.init = init
        self.input_names = tuple(input_names)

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
        num_sms: int = 132,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_harness: bool = True,
        harness_sym_size: int = 1024,
    ) -> EmittedMojo:
        """Generates Mojo source for NVIDIA Hopper.

        Args:
            num_sms: The number of SMs to run on. It must not exceed what the GPU has.
            group_m: The height, in tiles, of the groups in which tiles are handed to
                SMs.
            emit_baseline: Whether to also generate the same math as separate kernels,
                for comparison.
            emit_harness: Whether to also generate a ``main`` that checks and measures
                the megakernel.
            harness_sym_size: The size that ``main`` gives to symbolic dimensions.

        Returns:
            The generated source and its static resource use.

        Raises:
            CompileError: If this graph is not at :attr:`Stage.MKT_STAGE_B`, or does not
                fit the hardware.
        """
        emitted = self._native.emit_hopper_mojo(
            self._handle,
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline,
            emit_harness=emit_harness,
            harness_sym_size=harness_sym_size,
        )
        return EmittedMojo(
            *emitted,
            input_names=self.input_names,
            init_input_names=self.init.input_names if self.init is not None else (),
        )

    def __str__(self) -> str:
        return self.to_ir()

    def __repr__(self) -> str:
        stage = self.stage.name if self.stage is not None else "PARSED"
        return f"CompiledGraph({self.name!r}, stage={stage})"


def parse_ir(ir_text: str) -> CompiledGraph:
    """Reads a graph from the text that ``to_ir`` returns, and verifies it.

    Args:
        ir_text: The text of a graph before lowering, or of one lowered to a task graph.

    Returns:
        The graph.
    """
    native = NativeContext()
    return CompiledGraph(native, native.parse_ir(ir_text))
