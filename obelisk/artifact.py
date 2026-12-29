"""Emitted megakernels: what the compiler produces and the engine runs.

This module does not need the compiler, so a machine that only runs megakernels does not
either.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .dtype import DType

__all__ = [
    "RUNTIME_DIR",
    "BufferRole",
    "BufferSpec",
    "EmittedMojo",
    "TaskFamilySpec",
    "runtime_digest",
]

RUNTIME_DIR = Path(__file__).resolve().parent / "mojo"
"""The directory of the Mojo package ``runtime``, which emitted source imports."""

_MANIFEST = "manifest.json"


class BufferRole(StrEnum):
    """Who fills a buffer, and when."""

    INPUT = "input"
    """The caller, for each run."""

    WEIGHT = "weight"
    """The caller, once."""

    DERIVED = "derived"
    """The init step, once, from the weights."""

    STATE = "state"
    """The megakernel updates it in place, such as a KV cache. It starts as zeros."""

    OUTPUT = "output"
    """The megakernel, on each run."""


@dataclass(frozen=True, slots=True)
class BufferSpec:
    """One buffer that a megakernel runs on."""

    name: str
    """The name of the input or parameter it holds, or ``output_i``."""

    dtype: DType
    """The type of its elements. A weight of type ``mxfp4`` has 32-bit words instead."""

    shape: tuple[int | str, ...]
    """Its row-major shape, as it is stored. A string is a symbolic dimension."""

    role: BufferRole
    """Who fills it."""


@dataclass(frozen=True, slots=True)
class TaskFamilySpec:
    """What a profile needs to know about the tasks of one kernel."""

    name: str
    """Its name in the task graph."""

    kind: str
    """``"gemm"``, ``"attention"``, ``"gather"`` or ``"argmax"``."""

    code: int
    """The index of the first family with the same code. The layers of a model share theirs."""

    weight_bytes: int | None
    """The size of the right operands of its matrix products, which its tasks read from HBM.
    For a model these are the weights. It is ``None`` if it depends on a symbolic dimension."""


@dataclass(frozen=True, slots=True)
class EmittedMojo:
    """Mojo source for one GPU architecture, and what is needed to run it."""

    source: str
    """The source of the megakernel. Built as a shared library, it is a Python module."""

    graph_name: str
    """The name of the graph, which the generated functions are named after."""

    buffers: tuple[BufferSpec, ...]
    """The buffers of the megakernel, in the order that the module takes them."""

    init_buffers: tuple[BufferSpec, ...]
    """The weights that the init step reads, in order. Some may be in ``buffers`` too."""

    symbolic_dims: tuple[str, ...]
    """The symbolic dimensions, in the order that the module takes their sizes."""

    smem_bytes: int
    """The shared memory that the megakernel uses on each SM."""

    threads_per_cta: int
    """The threads that it runs on each SM."""

    register_budget_per_cta: int
    """The registers that its roles may use together on each SM."""

    task_families: tuple[TaskFamilySpec, ...]
    """The task families, one per kernel, in the order in which each SM runs them."""

    num_event_families: int
    """The number of event families, which order tasks across SMs."""

    @property
    def num_task_families(self) -> int:
        """The number of task families."""
        return len(self.task_families)

    def save(self, directory: str | Path) -> Path:
        """Writes the megakernel to ``directory``, for :meth:`load` on another machine.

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
        (out / f"{self.graph_name}.mojo").write_text(self.source, encoding="utf-8")
        (out / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> EmittedMojo:
        """Reads what :meth:`save` wrote.

        Args:
            directory: The directory that was passed to :meth:`save`.

        Returns:
            The megakernel.

        Raises:
            ValueError: If it was emitted for another version of the Mojo runtime.
        """
        path = Path(directory)
        manifest: dict[str, Any] = json.loads((path / _MANIFEST).read_text("utf-8"))
        if manifest.pop("runtime") != runtime_digest():
            raise ValueError(
                f"{path} was emitted for another version of `runtime`: emit it again"
            )
        for name in ("buffers", "init_buffers"):
            manifest[name] = tuple(
                BufferSpec(
                    b["name"],
                    DType(b["dtype"]),
                    tuple(b["shape"]),
                    BufferRole(b["role"]),
                )
                for b in manifest[name]
            )
        manifest["task_families"] = tuple(
            TaskFamilySpec(**family) for family in manifest["task_families"]
        )
        manifest["symbolic_dims"] = tuple(manifest["symbolic_dims"])
        source = (path / f"{manifest['graph_name']}.mojo").read_text(encoding="utf-8")
        return cls(source=source, **manifest)


def runtime_digest() -> str:
    """Identifies the version of ``runtime``, which emitted source has to match.

    Returns:
        The first 16 hexadecimal digits of a hash of its source files.
    """
    digest = hashlib.sha256()
    for path in sorted(RUNTIME_DIR.rglob("*.mojo")):
        digest.update(str(path.relative_to(RUNTIME_DIR)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
