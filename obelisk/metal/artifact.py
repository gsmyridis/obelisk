"""What the compiler emits for an Apple GPU.

This module does not need the compiler, so an artifact can be saved and run without it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .. import affine4
from ..artifact import BufferRole, BufferSpec
from ..dtype import DType

__all__ = [
    "DispatchSpec",
    "EmittedMetal",
    "StoredBuffer",
    "runtime_digest",
    "runtime_source",
]

_RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"

_RUNTIME_FILES = (
    "prelude",
    "packed",
    "matrix",
    "attention",
    "chunk_attention",
    "gated_delta",
    "rows",
    "megakernel",
)
"""The files of the Metal runtime, in the order in which they use each other."""

_MANIFEST = "manifest.json"

_PACKED_STEPS, _PACKED_WORDS = 128, 17
"""How many inputs a group of 4-bit weights has, and how many words, in what
:func:`obelisk.mxfp4.pack` returns."""


@dataclass(frozen=True, slots=True)
class StoredBuffer:
    """A buffer of a graph, and how its elements are stored."""

    name: str
    """The name of the input or parameter it holds, ``output_i`` or ``scratch_i``."""

    dtype: DType
    """The type of its elements in the graph."""

    shape: tuple[int | str, ...]
    """Its shape in the graph. A string is a symbolic dimension."""

    role: BufferRole | None
    """Who fills it, or ``None`` if it only holds values between dispatches."""

    order: tuple[int, ...] | None
    """The dimensions in the order in which they are stored, the contiguous one last. It is
    ``None`` for 4-bit weights, which are stored as :mod:`obelisk.metal.storage` describes."""

    @property
    def spec(self) -> BufferSpec:
        """What the caller passes or gets for it. This does not depend on how it is stored."""
        if self.role is None:
            raise ValueError(f"`{self.name}` is not visible to the caller")
        if not self.dtype.is_packed:
            return BufferSpec(self.name, self.dtype, self.shape, self.role)
        *stack, steps, outputs = self.shape
        assert isinstance(steps, int), "the compiler refuses symbolic sizes here"
        if self.dtype is DType.affine4:
            rows = (*stack, outputs, affine4.row_words(steps))
            return BufferSpec(self.name, DType.uint32, rows, self.role)
        words = -(-steps // _PACKED_STEPS) * _PACKED_WORDS
        return BufferSpec(self.name, DType.uint32, (*stack, words, outputs), self.role)


@dataclass(frozen=True, slots=True)
class DispatchSpec:
    """One launch of a kernel."""

    kernel: int
    """The number of its kernel. Number 3 is called ``k3`` in the source."""

    kind: str
    """``"contraction"``, ``"elementwise"``, or the name of what a kernel of the runtime does, such
    as ``"attention"``."""

    buffers: tuple[int, ...]
    """Its arguments, as indices of :attr:`EmittedMetal.stored`."""

    writes: tuple[bool, ...]
    """Whether it writes to each of them."""

    tasks: tuple[tuple[int | str, int], ...]
    """Pairs of a size and a tile. The number of tasks is the product of the tiles that each size
    has."""

    simdgroups: int
    """The SIMD groups of a threadgroup."""

    threadgroup_per_task: bool
    """Whether each task has a threadgroup of its own. If not, a core has one for all its tasks."""

    threadgroup_bytes: int
    """The threadgroup memory that it takes."""

    waits: bool
    """Whether it waits for all dispatches before it."""

    def num_threadgroups(self, dim_sizes: Mapping[str, int], num_cores: int) -> int:
        """Returns how many threadgroups are launched.

        Args:
            dim_sizes: The size of each symbolic dimension.
            num_cores: The cores of the GPU.
        """
        tasks = math.prod(
            -(-(size if isinstance(size, int) else dim_sizes[size]) // tile)
            for size, tile in self.tasks
        )
        return tasks if self.threadgroup_per_task else min(tasks, num_cores)


@dataclass(frozen=True, slots=True)
class EmittedMetal:
    """Metal source for one graph, and what is needed to run it."""

    source: str
    """The kernels of the graph. They use what :func:`runtime_source` returns, and a constant
    ``DIM_B`` for the size of each symbolic dimension ``B``."""

    graph_name: str
    """The name of the graph."""

    stored: tuple[StoredBuffer, ...]
    """All buffers."""

    init_buffers: tuple[BufferSpec, ...]
    """The weights that the init step reads."""

    symbolic_dims: tuple[str, ...]
    """The symbolic dimensions."""

    init: tuple[DispatchSpec, ...]
    """The dispatches that compute derived weights, once."""

    main: tuple[DispatchSpec, ...]
    """The dispatches of a run."""

    @property
    def buffers(self) -> tuple[BufferSpec, ...]:
        """The inputs, weights, state and outputs of the graph."""
        init_only = {spec.name for spec in self.init_buffers} - self._read_by_main()
        return tuple(
            buffer.spec
            for buffer in self.stored
            if buffer.role is not None and buffer.name not in init_only
        )

    @property
    def fits_megakernel(self) -> bool:
        """Whether a single dispatch can do a run, with one threadgroup for each core."""
        return not any(dispatch.threadgroup_per_task for dispatch in self.main)

    def _read_by_main(self) -> set[str]:
        return {self.stored[i].name for d in self.main for i in d.buffers}

    def save(self, directory: str | Path) -> Path:
        """Writes the graph to ``directory``, for :meth:`load`.

        Args:
            directory: The directory to write to. It is created if it does not exist.

        Returns:
            ``directory`` as a path.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        manifest = asdict(self)
        del manifest["source"]
        manifest["runtime"] = runtime_digest()
        (out / f"{self.graph_name}.metal").write_text(self.source, encoding="utf-8")
        (out / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> EmittedMetal:
        """Reads what :meth:`save` wrote.

        Args:
            directory: The directory that was passed to :meth:`save`.

        Returns:
            The graph.

        Raises:
            ValueError: If it was emitted for another version of the Metal runtime.
        """
        path = Path(directory)
        manifest: dict[str, Any] = json.loads((path / _MANIFEST).read_text("utf-8"))
        if manifest.pop("runtime") != runtime_digest():
            raise ValueError(
                f"{path} was emitted for another version of the Metal runtime: emit it again"
            )

        def dispatches(raw: list[dict[str, Any]]) -> tuple[DispatchSpec, ...]:
            return tuple(
                DispatchSpec(
                    **{
                        **d,
                        "buffers": tuple(d["buffers"]),
                        "writes": tuple(d["writes"]),
                        "tasks": tuple((size, tile) for size, tile in d["tasks"]),
                    }
                )
                for d in raw
            )

        return cls(
            source=(path / f"{manifest['graph_name']}.metal").read_text("utf-8"),
            graph_name=manifest["graph_name"],
            stored=tuple(
                StoredBuffer(
                    b["name"],
                    DType(b["dtype"]),
                    tuple(b["shape"]),
                    None if b["role"] is None else BufferRole(b["role"]),
                    None if b["order"] is None else tuple(b["order"]),
                )
                for b in manifest["stored"]
            ),
            init_buffers=tuple(
                BufferSpec(
                    b["name"],
                    DType(b["dtype"]),
                    tuple(b["shape"]),
                    BufferRole(b["role"]),
                )
                for b in manifest["init_buffers"]
            ),
            symbolic_dims=tuple(manifest["symbolic_dims"]),
            init=dispatches(manifest["init"]),
            main=dispatches(manifest["main"]),
        )


def runtime_source() -> str:
    """Returns the Metal source that emitted kernels use."""
    return "\n".join(
        (_RUNTIME_DIR / f"{name}.metal").read_text("utf-8") for name in _RUNTIME_FILES
    )


def runtime_digest() -> str:
    """Identifies the version of the Metal runtime, which emitted source has to match.

    Returns:
        The first 16 hexadecimal digits of a hash of its source.
    """
    return hashlib.sha256(runtime_source().encode()).hexdigest()[:16]
