"""Builds megakernels and runs them.

On a machine with an NVIDIA H100 or H200, with ``graph`` a :class:`~obelisk.graph.Graph` and
``weights`` the array of each of its parameters by name::

    from obelisk.engine import InferenceSession

    session = InferenceSession()
    compiled = session.compile(graph)
    model = session.init(compiled, weights_registry=weights)
    (y,) = model.execute(x)

Arrays are numpy arrays. Numpy has no bfloat16, so such a buffer is passed as the ``uint16``
array of its bits.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .artifact import RUNTIME_DIR, BufferRole, BufferSpec, EmittedMojo, runtime_digest
from .dtype import DType
from .timeline import Timeline

if TYPE_CHECKING:
    from .graph import Graph

__all__ = [
    "BuildError",
    "CompiledModel",
    "InferenceSession",
    "KernelResources",
    "Model",
]


class BuildError(RuntimeError):
    """Raised when Mojo cannot build a megakernel."""


@dataclass(frozen=True, slots=True)
class KernelResources:
    """What a kernel takes per thread, as the GPU's driver reports it after assembling it."""

    name: str
    """The name of the kernel."""

    registers: int
    """The registers. What the driver counts for a kernel that changes them while it runs, as
    megakernels do, has not been checked on a GPU."""

    spilled_bytes: int
    """Local memory, which emitted kernels use only for registers that did not fit."""


@dataclass(frozen=True, slots=True)
class CompiledModel:
    """A megakernel built for this machine."""

    emitted: EmittedMojo
    """What it was built from."""

    library: Path
    """The shared library, which is a Python extension module."""


class InferenceSession:
    """Compiles graphs and loads them onto the GPU.

    Args:
        cache_dir: Where to keep built megakernels, so that each is built once. Defaults to
            ``$OBELISK_CACHE_DIR``, or else ``~/.cache/obelisk``.
    """

    def __init__(self, *, cache_dir: str | Path | None = None) -> None:
        default = os.environ.get("OBELISK_CACHE_DIR", "~/.cache/obelisk")
        self._cache_dir = Path(cache_dir or default).expanduser()

    def compile(
        self, model: Graph | EmittedMojo, *, target_accelerator: str | None = None
    ) -> CompiledModel:
        """Builds ``model`` for this machine.

        Args:
            model: A graph, or what the compiler emitted for one. The latter does not need
                the compiler, only Mojo.
            target_accelerator: The GPU to build for, such as ``"sm_90"``. Defaults to the
                one in this machine.

        Returns:
            The built megakernel. The same ``model`` is built only once.

        Raises:
            CompileError: If the graph cannot be compiled.
            BuildError: If Mojo rejects the generated source.
        """
        emitted = model if isinstance(model, EmittedMojo) else model.emit_mojo()
        key = hashlib.sha256()
        # A library holds the path of the Mojo installation that built it.
        toolchain = importlib.util.find_spec("mojo")
        for part in (
            emitted.source,
            runtime_digest(),
            str(toolchain and toolchain.submodule_search_locations),
            _mojo_version(),
            # Mojo builds for this machine's GPU by default, and machines may share a cache.
            target_accelerator or f"default for {_gpu_names()}",
        ):
            key.update(part.encode() + b"\0")
        name = emitted.graph_name
        library = self._cache_dir / key.hexdigest()[:16] / f"{name}.so"
        if not library.exists():
            _build(emitted, library, target_accelerator)
        return CompiledModel(emitted, library)

    def init(
        self,
        compiled: CompiledModel,
        *,
        weights_registry: Mapping[str, Any] = MappingProxyType({}),
        dim_sizes: Mapping[str, int] = MappingProxyType({}),
        separate_kernels: bool = False,
    ) -> Model:
        """Loads a built megakernel and its weights onto the GPU.

        Args:
            compiled: The megakernel.
            weights_registry: The array of each weight by name. Arrays are read one at a
                time, so a mapping can load them lazily. It may also hold inputs that are
                the same for every run, which :meth:`Model.execute` then does not take.
            dim_sizes: The size of each symbolic dimension.
            separate_kernels: Whether to run each task family as a kernel of its own, to
                measure what fusing them gains.

        Returns:
            The model, ready to run.

        Raises:
            KeyError: If a weight or size is missing, or names nothing in the graph.
            ValueError: If an array has the wrong dtype or shape.
        """
        return Model(compiled, weights_registry, dim_sizes, separate_kernels)


class Model:
    """A megakernel on the GPU, with its weights and state.

    :meth:`InferenceSession.init` creates it. State, such as a KV cache, starts as zeros
    and lives as long as the model.
    """

    inputs: tuple[BufferSpec, ...]
    """What :meth:`execute` takes, in order."""

    outputs: tuple[BufferSpec, ...]
    """What :meth:`execute` returns, in order."""

    def __init__(
        self,
        compiled: CompiledModel,
        weights_registry: Mapping[str, Any],
        dim_sizes: Mapping[str, int],
        separate_kernels: bool,
    ) -> None:
        emitted = compiled.emitted
        _check_names(
            "dim_sizes", dim_sizes, emitted.symbolic_dims, emitted.symbolic_dims
        )
        self._dim_sizes = dict(dim_sizes)
        self._separate_kernels = separate_kernels
        self._buffers = emitted.buffers
        self._task_families = emitted.task_families
        self._index = {spec.name: i for i, spec in enumerate(emitted.buffers)}

        by_role = {
            role: [spec for spec in emitted.buffers if spec.role is role]
            for role in BufferRole
        }
        inputs = by_role[BufferRole.INPUT]
        weights = [*by_role[BufferRole.WEIGHT], *emitted.init_buffers]
        required = {spec.name for spec in weights}
        allowed = required | {spec.name for spec in inputs}
        _check_names("weights_registry", weights_registry, required, allowed)
        fixed = [spec for spec in inputs if spec.name in weights_registry]
        self.inputs = tuple(spec for spec in inputs if spec not in fixed)
        self.outputs = tuple(by_role[BufferRole.OUTPUT])

        self._program = _import_library(compiled).LoadedGraph(
            [self._num_bytes(spec) for spec in emitted.buffers],
            [self._dim_sizes[name] for name in emitted.symbolic_dims],
        )
        for spec in [*by_role[BufferRole.WEIGHT], *fixed]:
            array = self._as_host_array(spec, weights_registry[spec.name])
            self._program.write(self._index[spec.name], array.ctypes.data)
            self._program.synchronize()
        for spec in emitted.init_buffers:
            if spec.name in self._index:
                self._program.share_param(self._index[spec.name])
            else:
                array = self._as_host_array(spec, weights_registry[spec.name])
                self._program.add_param(array.nbytes, array.ctypes.data)
        self._program.prepare()

    def execute(self, *args: Any) -> list[np.ndarray]:
        """Runs the graph once and waits for the result.

        Args:
            *args: An array for each of :attr:`inputs`.

        Returns:
            An array for each of :attr:`outputs`.

        Raises:
            TypeError: If the number of arrays is wrong.
            ValueError: If an array has the wrong dtype or shape.
        """
        if len(args) != len(self.inputs):
            names = [spec.name for spec in self.inputs]
            raise TypeError(f"expected {len(names)} inputs {names}, got {len(args)}")
        # The copies are asynchronous: `arrays` keeps their source alive until `read`.
        arrays = [
            self._as_host_array(s, a) for s, a in zip(self.inputs, args, strict=True)
        ]
        for spec, array in zip(self.inputs, arrays, strict=True):
            self._program.write(self._index[spec.name], array.ctypes.data)
        self._program.launch(self._separate_kernels)
        return self._read(self.outputs)

    def read(self, name: str) -> np.ndarray:
        """Copies any buffer of the graph from the GPU, such as a KV cache, for debugging.

        Args:
            name: The name of one of ``buffers`` of the
                :class:`~obelisk.artifact.EmittedMojo`.

        Returns:
            Its content after the last run.
        """
        return self._read([self._buffers[self._index[name]]])[0]

    def kernels(self) -> list[KernelResources]:
        """Asks the driver what the kernels of :meth:`execute` take. A kernel that spills
        registers computes the right thing, but slowly."""
        return [
            KernelResources(str(name), int(registers), int(local_bytes))
            for name, registers, local_bytes in self._program.kernels(
                self._separate_kernels
            )
        ]

    def timeline(self) -> Timeline:
        """Copies from the GPU what each SM did when during the last :meth:`execute`.

        Returns:
            The timeline.

        Raises:
            Exception: If the graph was emitted without ``profile=True``.
        """
        num_sms, num_words = self._program.records_shape()
        words = np.empty((int(num_sms), int(num_words)), np.uint64)
        self._program.read_records(words.ctypes.data)
        self._program.synchronize()
        return Timeline.from_words(words, self._task_families)

    def _read(self, specs: Sequence[BufferSpec]) -> list[np.ndarray]:
        arrays = [
            np.empty(self._shape(spec), _NUMPY_DTYPES[spec.dtype]) for spec in specs
        ]
        for spec, array in zip(specs, arrays, strict=True):
            self._program.read(self._index[spec.name], array.ctypes.data)
        self._program.synchronize()
        return arrays

    def _shape(self, spec: BufferSpec) -> tuple[int, ...]:
        return tuple(
            d if isinstance(d, int) else self._dim_sizes[d] for d in spec.shape
        )

    def _num_bytes(self, spec: BufferSpec) -> int:
        return math.prod(self._shape(spec)) * _NUMPY_DTYPES[spec.dtype].itemsize

    def _as_host_array(self, spec: BufferSpec, value: Any) -> np.ndarray:
        """Returns ``value`` as a contiguous array, if it has the type of ``spec``."""
        array = np.asarray(value)
        dtype, shape = _NUMPY_DTYPES[spec.dtype], self._shape(spec)
        if array.dtype != dtype or array.shape != shape:
            raise ValueError(
                f"`{spec.name}` takes a {dtype} array of shape {shape}, "
                f"got {array.dtype} of shape {array.shape}"
            )
        return np.ascontiguousarray(array)


_NUMPY_DTYPES = {
    DType.bool: np.dtype(np.bool_),
    DType.int8: np.dtype(np.int8),
    DType.int16: np.dtype(np.int16),
    DType.int32: np.dtype(np.int32),
    DType.int64: np.dtype(np.int64),
    DType.uint8: np.dtype(np.uint8),
    DType.uint16: np.dtype(np.uint16),
    DType.uint32: np.dtype(np.uint32),
    DType.uint64: np.dtype(np.uint64),
    DType.float16: np.dtype(np.float16),
    DType.bfloat16: np.dtype(np.uint16),
    DType.float32: np.dtype(np.float32),
    DType.float64: np.dtype(np.float64),
    DType.float8_e4m3fn: np.dtype(np.uint8),
    DType.float8_e5m2: np.dtype(np.uint8),
}
"""How each element type is held in numpy. Types that it lacks are held as their bits."""


def _check_names(
    what: str,
    given: Collection[str],
    required: Collection[str],
    allowed: Collection[str],
) -> None:
    if missing := set(required) - set(given):
        raise KeyError(f"{what} is missing {sorted(missing)}")
    if unknown := set(given) - set(allowed):
        raise KeyError(f"{what} names nothing in the graph: {sorted(unknown)}")


def _mojo_version() -> str:
    for package in ("mojo", "max"):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


def _gpu_names() -> str:
    """Returns the names of the NVIDIA GPUs of this machine, one per line."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return ""
    command = [smi, "--query-gpu=name", "--format=csv,noheader"]
    return subprocess.run(command, capture_output=True, text=True).stdout


def _build(emitted: EmittedMojo, library: Path, target_accelerator: str | None) -> None:
    """Writes the shared library of ``emitted`` to ``library``."""
    try:
        from mojo.run import subprocess_run_mojo
    except ImportError as error:
        raise BuildError("building a megakernel needs the `mojo` package") from error
    library.parent.mkdir(parents=True, exist_ok=True)
    # Built aside and moved, so that another process never loads half a library.
    with tempfile.TemporaryDirectory(dir=library.parent) as tmp:
        source = Path(tmp) / f"{emitted.graph_name}.mojo"
        source.write_text(emitted.source, encoding="utf-8")
        built = Path(tmp) / library.name
        command = ["build", "--emit", "shared-lib", "-I", str(RUNTIME_DIR)]
        if target_accelerator is not None:
            command += ["--target-accelerator", target_accelerator]
        done = subprocess_run_mojo(
            [*command, str(source), "-o", str(built)], capture_output=True, text=True
        )
        if done.returncode != 0:
            raise BuildError(
                f"mojo cannot build `{emitted.graph_name}`:\n{done.stderr[-8000:]}"
            )
        built.replace(library)


def _import_library(compiled: CompiledModel) -> Any:
    """Imports the shared library, whose ``Model`` runs the megakernel on raw pointers."""
    name = compiled.emitted.graph_name
    loader = importlib.machinery.ExtensionFileLoader(name, str(compiled.library))
    spec = importlib.util.spec_from_file_location(name, compiled.library, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module
