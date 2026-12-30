"""Builds graphs and runs them: megakernels on an NVIDIA H100, H200 or B200, and Metal source on a
Mac with an M3 or later.

With ``graph`` a :class:`~obelisk.graph.Graph` and
``weights`` the array of each of its parameters by name::

    from obelisk.engine import InferenceSession

    session = InferenceSession()
    compiled = session.compile(graph)
    model = session.init(compiled, weights_registry=weights)
    (y,) = model.execute(x)

``model.start`` does not wait for the result, and the next run can use it on the GPU.

Arrays are numpy arrays. Numpy has no bfloat16, so such a buffer is passed as the ``uint16``
array of its bits.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .arrays import NUMPY_DTYPES, as_array, check_names, shape_of
from .artifact import RUNTIME_DIR, BufferRole, BufferSpec, EmittedMojo, runtime_digest
from .metal.artifact import EmittedMetal
from .metal.device import Device, is_available
from .metal.model import MetalModel
from .timeline import Timeline

if TYPE_CHECKING:
    from .graph import Graph

__all__ = [
    "BuildError",
    "CompiledMetal",
    "CompiledModel",
    "InferenceSession",
    "KernelResources",
    "Model",
    "Output",
    "Run",
]


class BuildError(RuntimeError):
    """Raised when Mojo cannot build a megakernel."""


@dataclass(frozen=True, slots=True)
class KernelResources:
    """What a kernel takes per thread, as the GPU's driver reports it after assembling it."""

    name: str
    """The name of the kernel."""

    registers: int
    """Registers per thread at launch, before `setmaxnreg` moves any."""

    spilled_bytes: int
    """Local memory, which emitted kernels use only for registers that did not fit."""


@dataclass(frozen=True, slots=True)
class CompiledModel:
    """A megakernel built for this machine."""

    emitted: EmittedMojo
    """What it was built from."""

    library: Path
    """The shared library, which is a Python extension module."""


@dataclass(frozen=True, slots=True)
class CompiledMetal:
    """A graph for the GPU of a Mac. Metal compiles its source when it is loaded, because the source
    depends on the size of each symbolic dimension."""

    emitted: EmittedMetal
    """The graph."""


class InferenceSession:
    """Compiles graphs and loads them onto the GPU.

    Args:
        cache_dir: Where to keep built megakernels, so that each is built once. Defaults to
            ``$OBELISK_CACHE_DIR``, or else ``~/.cache/obelisk``.
    """

    _metal_device: Device | None = None

    def __init__(self, *, cache_dir: str | Path | None = None) -> None:
        default = os.environ.get("OBELISK_CACHE_DIR", "~/.cache/obelisk")
        self._cache_dir = Path(cache_dir or default).expanduser()

    @overload
    def compile(
        self, model: EmittedMojo, *, target_accelerator: str | None = None
    ) -> CompiledModel: ...
    @overload
    def compile(
        self, model: EmittedMetal, *, target_accelerator: str | None = None
    ) -> CompiledMetal: ...
    @overload
    def compile(
        self, model: Graph, *, target_accelerator: str | None = None
    ) -> CompiledModel | CompiledMetal: ...

    def compile(
        self,
        model: Graph | EmittedMojo | EmittedMetal,
        *,
        target_accelerator: str | None = None,
    ) -> CompiledModel | CompiledMetal:
        """Builds ``model`` for this machine.

        Args:
            model: A graph, or what the compiler emitted for one. The latter does not need
                the compiler, only Mojo. A graph becomes Metal source on a Mac.
            target_accelerator: The GPU to build for, such as ``"sm_90"``. Defaults to the
                one in this machine. Metal ignores it.

        Returns:
            The built megakernel, or the Metal source as it is. The same ``model`` is built only
            once.

        Raises:
            CompileError: If the graph cannot be compiled.
            BuildError: If Mojo rejects the generated source.
        """
        if isinstance(model, EmittedMetal):
            return CompiledMetal(model)
        if not isinstance(model, EmittedMojo) and is_available():
            return CompiledMetal(model.emit_metal())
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

    @overload
    def init(
        self,
        compiled: CompiledModel,
        *,
        weights_registry: Mapping[str, Any] = MappingProxyType({}),
        dim_sizes: Mapping[str, int] = MappingProxyType({}),
        separate_kernels: bool = False,
    ) -> Model: ...
    @overload
    def init(
        self,
        compiled: CompiledMetal,
        *,
        weights_registry: Mapping[str, Any] = MappingProxyType({}),
        dim_sizes: Mapping[str, int] = MappingProxyType({}),
        separate_kernels: bool = False,
        shared_with: MetalModel | None = None,
    ) -> MetalModel: ...
    @overload
    def init(
        self,
        compiled: CompiledModel | CompiledMetal,
        *,
        weights_registry: Mapping[str, Any] = MappingProxyType({}),
        dim_sizes: Mapping[str, int] = MappingProxyType({}),
        separate_kernels: bool = False,
    ) -> Model | MetalModel: ...

    def init(
        self,
        compiled: CompiledModel | CompiledMetal,
        *,
        weights_registry: Mapping[str, Any] = MappingProxyType({}),
        dim_sizes: Mapping[str, int] = MappingProxyType({}),
        separate_kernels: bool = False,
        shared_with: MetalModel | None = None,
    ) -> Model | MetalModel:
        """Loads a built graph and its weights onto the GPU.

        Args:
            compiled: What :meth:`compile` returned.
            weights_registry: The array of each weight by name. Arrays are read one at a
                time, so a mapping can load them lazily. It may also hold inputs that are
                the same for every run, which :meth:`Model.execute` then does not take.
            dim_sizes: The size of each symbolic dimension.
            separate_kernels: Whether to run each task family as a kernel of its own, to
                measure what fusing them gains.
            shared_with: On a Mac, a model that already has the weights and the state. See
                :class:`~obelisk.metal.model.MetalModel`.

        Returns:
            The model, ready to run.

        Raises:
            KeyError: If a weight or size is missing, or names nothing in the graph.
            ValueError: If an array has the wrong dtype or shape.
            MetalError: If Metal cannot load the graph.
        """
        if isinstance(compiled, CompiledMetal):
            if self._metal_device is None:
                self._metal_device = Device(self._cache_dir)
            return MetalModel(
                self._metal_device,
                compiled.emitted,
                weights_registry,
                dim_sizes,
                separate_kernels,
                shared_with,
            )
        if shared_with is not None:
            raise ValueError("only models on a Mac can share buffers")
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
        check_names(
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
        check_names("weights_registry", weights_registry, required, allowed)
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
        self._last_run: Run | None = None
        self._free_staging: list[_Staging] = []

    def execute(self, *args: Any) -> list[np.ndarray]:
        """Runs the graph once and waits for the result.

        Args:
            *args: What :meth:`start` takes.

        Returns:
            An array for each of :attr:`outputs`.

        Raises:
            TypeError: If the number of arguments is wrong.
            ValueError: If an argument has the wrong dtype or shape.
        """
        return self.start(*args).wait()

    def start(self, *args: Any) -> Run:
        """Starts one run of the graph, after those that were started before.

        A loop that feeds a result back keeps the GPU busy if it starts the next run before it
        waits for the last one::

            run = model.start(token, position)
            for position in positions:
                following = model.start(run.outputs[0], position)
                (token,) = run.wait()
                run = following

        Args:
            *args: An array for each of :attr:`inputs`, or an output of the last run, which is
                then copied on the GPU.

        Returns:
            The run, whose results :meth:`Run.wait` returns.

        Raises:
            TypeError: If the number of arguments is wrong.
            ValueError: If an argument has the wrong dtype or shape, or is an output of an
                earlier run than the last.
        """
        if len(args) != len(self.inputs):
            names = [spec.name for spec in self.inputs]
            raise TypeError(f"expected {len(names)} inputs {names}, got {len(args)}")
        # Checks everything before anything is started.
        values = [
            self._check_output(spec, arg)
            if isinstance(arg, Output)
            else self._as_host_array(spec, arg)
            for spec, arg in zip(self.inputs, args, strict=True)
        ]
        staging = self._free_staging.pop() if self._free_staging else self._stage()
        for spec, value, host in zip(self.inputs, values, staging.inputs, strict=True):
            target = self._index[spec.name]
            if isinstance(value, Output):
                self._program.copy(self._index[value.spec.name], target)
            else:
                host[...] = value
                self._program.write(target, host.ctypes.data)
        self._program.launch(self._separate_kernels)
        for spec, host in zip(self.outputs, staging.outputs, strict=True):
            self._program.read(self._index[spec.name], host.ctypes.data)
        self._program.mark(staging.marker)
        self._last_run = Run(self, staging)
        return self._last_run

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
            np.empty(self._shape(spec), NUMPY_DTYPES[spec.dtype]) for spec in specs
        ]
        for spec, array in zip(specs, arrays, strict=True):
            self._program.read(self._index[spec.name], array.ctypes.data)
        self._program.synchronize()
        return arrays

    def _stage(self) -> _Staging:
        """Allocates what a run needs on the host."""

        def allocate(spec: BufferSpec) -> np.ndarray:
            num_bytes = self._num_bytes(spec)
            address = int(self._program.add_host_buffer(num_bytes))
            memory = (ctypes.c_uint8 * num_bytes).from_address(address)
            array = np.frombuffer(memory, NUMPY_DTYPES[spec.dtype])
            return array.reshape(self._shape(spec))

        return _Staging(
            [allocate(spec) for spec in self.inputs],
            [allocate(spec) for spec in self.outputs],
            int(self._program.add_marker()),
        )

    def _check_output(self, spec: BufferSpec, output: Output) -> Output:
        """Returns ``output`` if it is still on the GPU and has the type of ``spec``."""
        if output.run is not self._last_run:
            raise ValueError(f"`{output.spec.name}` is not from the last run")
        if (output.spec.dtype, self._shape(output.spec)) != (
            spec.dtype,
            self._shape(spec),
        ):
            raise ValueError(
                f"`{output.spec.name}` has another type than `{spec.name}`"
            )
        return output

    def _shape(self, spec: BufferSpec) -> tuple[int, ...]:
        return shape_of(spec, self._dim_sizes)

    def _num_bytes(self, spec: BufferSpec) -> int:
        return math.prod(self._shape(spec)) * NUMPY_DTYPES[spec.dtype].itemsize

    def _as_host_array(self, spec: BufferSpec, value: Any) -> np.ndarray:
        """Returns ``value`` as a contiguous array, if it has the type of ``spec``."""
        return np.ascontiguousarray(as_array(spec, value, self._dim_sizes))


class Run:
    """A run that :meth:`Model.start` started."""

    outputs: tuple[Output, ...]
    """The results on the GPU, as arguments of the next run."""

    def __init__(self, model: Model, staging: _Staging) -> None:
        self.outputs = tuple(Output(self, spec) for spec in model.outputs)
        self._model = model
        self._staging: _Staging | None = staging

    def wait(self) -> list[np.ndarray]:
        """Waits until this run is done, but not for those that were started after it.

        Returns:
            An array for each of :attr:`Model.outputs`.

        Raises:
            RuntimeError: If the results were already returned.
        """
        if self._staging is None:
            raise RuntimeError("the results of this run were already returned")
        self._model._program.wait(self._staging.marker)
        results = [host.copy() for host in self._staging.outputs]
        # Only now can another run write there.
        self._model._free_staging.append(self._staging)
        self._staging = None
        return results


@dataclass(frozen=True, slots=True, eq=False)
class Output:
    """A result that is still on the GPU. The next run overwrites it."""

    run: Run
    spec: BufferSpec


@dataclass(frozen=True, slots=True)
class _Staging:
    """The host's side of one run. Each run that is not waited for has its own."""

    inputs: list[np.ndarray]
    outputs: list[np.ndarray]
    marker: int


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
