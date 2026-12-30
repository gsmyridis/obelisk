"""Loads a graph onto the GPU of a Mac and runs it."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..arrays import NUMPY_DTYPES, as_array, check_names, shape_of
from ..artifact import BufferRole, BufferSpec
from . import storage
from .artifact import DispatchSpec, EmittedMetal, StoredBuffer, runtime_source
from .device import Buffer, Device, Dispatch, MetalError, Pipeline, Slice, Started
from .megakernel import KERNEL, Megakernel, Program, add_progress

__all__ = ["DispatchTime", "MetalModel", "MetalOutput", "MetalRun"]


@dataclass(frozen=True, slots=True)
class DispatchTime:
    """How long one dispatch took when nothing else ran."""

    kernel: int
    """The number of its kernel."""

    kind: str
    """The kind of the kernel, as in :attr:`~obelisk.metal.artifact.DispatchSpec.kind`."""

    seconds: float
    """The time from its begin to its end."""

    weight_bytes: int
    """The size of the weights among its arguments."""


class MetalModel:
    """A graph on the GPU, with its weights and state.

    :meth:`obelisk.engine.InferenceSession.init` creates it. It is used like
    :class:`obelisk.engine.Model`.

    Args:
        device: The GPU.
        emitted: The graph.
        weights_registry: The array of each weight by name, and of inputs that are the same for
            every run.
        dim_sizes: The size of each symbolic dimension.
        separate_kernels: Whether to launch each kernel by itself instead of one megakernel. This is
            always done if the graph has kernels that do not fit into one.
        shared_with: A model that already has the weights and the state, under the same names, for
            which ``weights_registry`` has to be empty. Runs of both are done in the order in which
            they are started. The state may be that of one sequence, if the other model has it for
            a batch: each run then chooses the sequence.

    Raises:
        KeyError: If a weight or size is missing, or names nothing in the graph.
        ValueError: If an array has the wrong dtype or shape.
        MetalError: If Metal rejects the source, or there is not enough memory.
    """

    inputs: tuple[BufferSpec, ...]
    """What :meth:`execute` takes, in order."""

    outputs: tuple[BufferSpec, ...]
    """What :meth:`execute` returns, in order."""

    def __init__(
        self,
        device: Device,
        emitted: EmittedMetal,
        weights_registry: Mapping[str, Any],
        dim_sizes: Mapping[str, int],
        separate_kernels: bool = False,
        shared_with: MetalModel | None = None,
    ) -> None:
        dims = emitted.symbolic_dims
        check_names("dim_sizes", dim_sizes, dims, dims)
        self._device = device
        self._emitted = emitted
        self._dim_sizes = dict(dim_sizes)
        self._index = {buffer.name: i for i, buffer in enumerate(emitted.stored)}
        self._slices: dict[int, tuple[Buffer, int]] = {}
        shared = {} if shared_with is None else self._find_shared(shared_with)
        given = [b for b in emitted.stored if b.role is BufferRole.INPUT]
        weights = [b for b in emitted.stored if b.role is BufferRole.WEIGHT]
        if shared_with is not None:
            weights = []
        required = {buffer.name for buffer in weights}
        allowed = required | {buffer.name for buffer in given}
        check_names("weights_registry", weights_registry, required, allowed)
        fixed = [buffer for buffer in given if buffer.name in weights_registry]
        inputs = [b for b in given if b not in fixed and b.name not in shared]
        outputs = [b for b in emitted.stored if b.role is BufferRole.OUTPUT]
        self.inputs = tuple(buffer.spec for buffer in inputs)
        self.outputs = tuple(buffer.spec for buffer in outputs)

        separate_kernels |= not emitted.fits_megakernel
        # Before the weights, so that a mistake in the source shows up early.
        pipeline = None if separate_kernels else self._compile([KERNEL])[0]
        self._separate: _Prepared | None = None
        if separate_kernels:
            self._separate = self._prepare(emitted.main)
        # The buffers that each run has of its own are not among these.
        own = {buffer.name for buffer in (*inputs, *outputs)}
        own |= {emitted.stored[i].name for i in self._slices}
        if shared_with is not None:
            # What only the init step reads, which is done.
            own |= {spec.name for spec in emitted.init_buffers} - shared.keys()
        self._buffers = [
            None if b.name in own else shared.get(b.name) or self._allocate(b)
            for b in emitted.stored
        ]
        for buffer in (*weights, *fixed):
            array = as_array(buffer.spec, weights_registry[buffer.name], dim_sizes)
            memory = self._shared(buffer.name).memory
            storage.store(buffer, array, memory, self._dim_sizes)
        if emitted.init and shared_with is None:
            self._run_init()
        self._progress: Buffer = (
            add_progress(device) if shared_with is None else shared_with._progress
        )
        self._megakernel: Megakernel | None = None
        if pipeline is not None:
            self._megakernel = Megakernel(
                device, pipeline, emitted.main, self._buffers, self._progress
            )
        self._last_run: MetalRun | None = None
        self._free: list[_RunBuffers] = []

    # -------------------------------------------------------------------
    # Runs
    # -------------------------------------------------------------------

    def execute(self, *args: Any, sequence: int = 0) -> list[np.ndarray]:
        """Runs the graph once and waits for the result.

        Args:
            *args: What :meth:`start` takes.
            sequence: As for :meth:`start`.

        Returns:
            An array for each of :attr:`outputs`.

        Raises:
            TypeError: If the number of arguments is wrong.
            ValueError: If an argument has the wrong dtype or shape.
            MetalError: If the GPU could not finish the run.
        """
        return self.start(*args, sequence=sequence).wait()

    def start(self, *args: Any, sequence: int = 0) -> MetalRun:
        """Starts one run of the graph, after those that were started before.

        Args:
            *args: An array for each of :attr:`inputs`, or an output of the last run, which the GPU
                then reads where it is.
            sequence: The sequence whose state it uses, if this model shares that of a batch.

        Returns:
            The run, whose results :meth:`MetalRun.wait` returns.

        Raises:
            TypeError: If the number of arguments is wrong.
            ValueError: If an argument has the wrong dtype or shape, or is an output of an
                earlier run than the last.
        """
        buffers, bound = self._bind(args)
        for i, (buffer, num_bytes) in self._slices.items():
            bound[i] = Slice(buffer, sequence * num_bytes)
        if self._megakernel is not None and buffers.program is not None:
            started = self._megakernel.start(buffers.program, bound)
            self._last_run = MetalRun(self, buffers, started, self._megakernel)
            return self._last_run
        return self._start_separate(buffers, bound)

    def _start_separate(
        self, buffers: _RunBuffers, bound: Mapping[int, Slice], *, timed: bool = False
    ) -> MetalRun:
        """Launches every kernel by itself."""
        if self._separate is None:
            self._separate = self._prepare(self._emitted.main)
        prepared = self._separate
        started = self._device.start(
            prepared.dispatches, self._args(prepared, bound), timed=timed
        )
        self._last_run = MetalRun(self, buffers, started)
        return self._last_run

    def profile(self, *args: Any) -> tuple[list[np.ndarray], list[DispatchTime]]:
        """Runs the graph once, one dispatch at a time.

        The times add up to more than a normal run takes, for which there is one megakernel.

        Args:
            *args: What :meth:`start` takes.

        Returns:
            The results, and how long each dispatch took.
        """
        run = self._start_separate(*self._bind(args), timed=True)
        results = run.wait()
        times = run.timestamps().astype(np.int64)
        return results, [
            DispatchTime(d.kernel, d.kind, float(end - begin) * 1e-9, self._weights(d))
            for d, (begin, end) in zip(self._emitted.main, times, strict=True)
        ]

    def read(self, name: str) -> np.ndarray:
        """Copies a buffer that is not an input or output, such as a KV cache, for debugging.

        Args:
            name: The name of one of :attr:`~obelisk.metal.artifact.EmittedMetal.stored`.

        Returns:
            Its content after the last run that was waited for.
        """
        buffer = self._emitted.stored[self._index[name]]
        return storage.load(buffer, self._shared(name).memory, self._dim_sizes)

    def weight_bytes(self) -> int:
        """Returns the size of the weights that a run reads, not counting how often."""
        used = {i for d in self._emitted.main for i in d.buffers}
        return sum(self._num_bytes(i) for i in used if self._is_weight(i))

    # -------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------

    def _compile(self, kernels: Sequence[str]) -> list[Pipeline]:
        sizes = "".join(
            f"constant constexpr uint DIM_{name} = {self._dim_sizes[name]};\n"
            for name in self._emitted.symbolic_dims
        )
        source = "\n".join((runtime_source(), sizes, self._emitted.source))
        return self._device.compile(source, kernels)

    def _prepare(self, specs: Sequence[DispatchSpec]) -> _Prepared:
        """Compiles the kernels of dispatches, and puts these in the form that the device takes."""
        kernels = list(dict.fromkeys(spec.kernel for spec in specs))
        compiled = self._compile([f"k{kernel}" for kernel in kernels])
        pipelines = dict(zip(kernels, compiled, strict=True))
        dispatches = (Dispatch * len(specs))()
        args: list[int] = []
        for dispatch, spec in zip(dispatches, specs, strict=True):
            pipeline = pipelines[spec.kernel]
            threads = spec.simdgroups * 32
            if threads > pipeline.max_threads:
                raise ValueError(
                    f"kernel `k{spec.kernel}` uses so many registers that only "
                    f"{pipeline.max_threads} threads fit on a core, not {threads}"
                )
            dispatch.pipeline = pipeline.handle
            dispatch.first_arg = len(args)
            dispatch.num_args = len(spec.buffers)
            dispatch.threadgroups = spec.num_threadgroups(
                self._dim_sizes, self._device.num_cores
            )
            dispatch.threads = threads
            dispatch.threadgroup_bytes = spec.threadgroup_bytes
            dispatch.waits = spec.waits
            args.extend(spec.buffers)
        return _Prepared(list(pipelines.values()), dispatches, args)

    def _run_init(self) -> None:
        """Computes the derived weights, and frees the weights that only this needed."""
        init = self._prepare(self._emitted.init)
        self._device.start(init.dispatches, self._args(init, {})).wait()
        used = {i for spec in self._emitted.main for i in spec.buffers}
        for i in set(init.args) - used:
            self._buffers[i] = None

    def _find_shared(self, other: MetalModel) -> dict[str, Buffer]:
        """The buffers of ``other`` that this model uses, by name. State that ``other`` has for
        several sequences goes to ``_slices`` instead."""

        def derived(model: MetalModel) -> list[StoredBuffer]:
            return [b for b in model._emitted.stored if b.role is BufferRole.DERIVED]

        # Derived weights have no name of their own. Graphs of the same layers derive them in the
        # same order.
        names = {
            ours.name: theirs.name
            for ours, theirs in zip(derived(self), derived(other), strict=True)
        }
        found = {}
        roles = (
            BufferRole.INPUT,
            BufferRole.STATE,
            BufferRole.DERIVED,
            BufferRole.WEIGHT,
        )
        for i, buffer in enumerate(self._emitted.stored):
            theirs = other._index.get(names.get(buffer.name, buffer.name))
            memory = None if theirs is None else other._buffers[theirs]
            if buffer.role not in roles or theirs is None or memory is None:
                is_read = any(i in spec.buffers for spec in self._emitted.main)
                if is_read and buffer.role in roles[1:]:
                    raise KeyError(f"the other model has no `{buffer.name}`")
                continue
            stored = other._emitted.stored[theirs]
            size = storage.num_bytes(buffer, self._dim_sizes)
            whole = storage.num_bytes(stored, other._dim_sizes)
            shapes = [
                shape_of(b.spec, model._dim_sizes)
                for b, model in ((buffer, self), (stored, other))
            ]
            if buffer.dtype is stored.dtype and shapes[0] == shapes[1]:
                same_order = buffer.order == stored.order
                if not same_order:
                    raise ValueError(
                        f"both graphs store `{buffer.name}` in other orders"
                    )
                found[buffer.name] = memory
            elif buffer.role is BufferRole.STATE and shapes[0] == shapes[1][1:]:
                assert whole == size * shapes[1][0]
                self._slices[i] = (memory, size)
            else:
                raise ValueError(f"`{buffer.name}` has another type in both graphs")
        return found

    def _allocate(self, buffer: StoredBuffer) -> Buffer:
        # Only the init step writes to these, and nothing runs at the same time.
        constant = buffer.role in (BufferRole.WEIGHT, BufferRole.DERIVED)
        size = storage.num_bytes(buffer, self._dim_sizes)
        return Buffer(self._device, size, constant=constant)

    def _shared(self, name: str) -> Buffer:
        """The buffer that all runs share."""
        buffer = self._buffers[self._index[name]]
        if buffer is None:
            raise KeyError(f"`{name}` is an input, an output or no longer needed")
        return buffer

    def _is_weight(self, i: int) -> bool:
        return self._emitted.stored[i].role in (BufferRole.WEIGHT, BufferRole.DERIVED)

    def _num_bytes(self, i: int) -> int:
        return storage.num_bytes(self._emitted.stored[i], self._dim_sizes)

    def _weights(self, dispatch: DispatchSpec) -> int:
        return sum(self._num_bytes(i) for i in dispatch.buffers if self._is_weight(i))

    # -------------------------------------------------------------------
    # Arguments
    # -------------------------------------------------------------------

    def _bind(self, args: Sequence[Any]) -> tuple[_RunBuffers, dict[int, Slice]]:
        """Checks the arguments of a run, and chooses the buffer of each input and output."""
        if len(args) != len(self.inputs):
            names = [spec.name for spec in self.inputs]
            raise TypeError(f"expected {len(names)} inputs {names}, got {len(args)}")
        # Checks everything before anything is written.
        values = [
            self._check_output(spec, arg)
            if isinstance(arg, MetalOutput)
            else as_array(spec, arg, self._dim_sizes)
            for spec, arg in zip(self.inputs, args, strict=True)
        ]
        buffers = self._free.pop() if self._free else self._add_run_buffers()
        bound = {}
        for spec, value, own in zip(self.inputs, values, buffers.inputs, strict=True):
            if isinstance(value, MetalOutput):
                bound[self._index[spec.name]] = Slice(value.buffer)
            else:
                _as_numpy(spec, own, self._dim_sizes)[...] = value
                bound[self._index[spec.name]] = Slice(own)
        for spec, own in zip(self.outputs, buffers.outputs, strict=True):
            bound[self._index[spec.name]] = Slice(own)
        return buffers, bound

    def _args(self, prepared: _Prepared, bound: Mapping[int, Slice]) -> list[Slice]:
        args = []
        for i in prepared.args:
            buffer = self._buffers[i]
            args.append(bound[i] if buffer is None else Slice(buffer))
        return args

    def _add_run_buffers(self) -> _RunBuffers:
        def allocate(specs: Sequence[BufferSpec]) -> list[Buffer]:
            buffers = [self._emitted.stored[self._index[s.name]] for s in specs]
            return [self._allocate(buffer) for buffer in buffers]

        program = self._megakernel.add_program() if self._megakernel else None
        return _RunBuffers(allocate(self.inputs), allocate(self.outputs), program)

    def _check_output(self, spec: BufferSpec, output: MetalOutput) -> MetalOutput:
        """Returns ``output`` if it is still on the GPU and has the type of ``spec``."""
        if output.run is not self._last_run:
            raise ValueError(f"`{output.spec.name}` is not from the last run")
        types = [(s.dtype, shape_of(s, self._dim_sizes)) for s in (output.spec, spec)]
        if types[0] != types[1]:
            raise ValueError(
                f"`{output.spec.name}` has another type than `{spec.name}`"
            )
        return output


class MetalRun:
    """A run that :meth:`MetalModel.start` started."""

    outputs: tuple[MetalOutput, ...]
    """The results on the GPU, as arguments of the next run."""

    def __init__(
        self,
        model: MetalModel,
        buffers: _RunBuffers,
        started: Started,
        megakernel: Megakernel | None = None,
    ) -> None:
        self.outputs = tuple(
            MetalOutput(self, spec, buffer)
            for spec, buffer in zip(model.outputs, buffers.outputs, strict=True)
        )
        self.gpu_seconds: float | None = None
        """How long the GPU took, once :meth:`wait` has returned."""
        self._model = model
        self._buffers: _RunBuffers | None = buffers
        self._started = started
        self._megakernel = megakernel

    def wait(self) -> list[np.ndarray]:
        """Waits until this run is done, but not for those that were started after it.

        Returns:
            An array for each of :attr:`MetalModel.outputs`.

        Raises:
            RuntimeError: If the results were already returned.
            MetalError: If the GPU could not finish the run.
        """
        if self._buffers is None:
            raise RuntimeError("the results of this run were already returned")
        self.gpu_seconds = self._started.wait()
        self._check_finished(self._buffers)
        results = [
            _as_numpy(output.spec, output.buffer, self._model._dim_sizes).copy()
            for output in self.outputs
        ]
        # The next run may still read an output there, but Metal orders a later one that writes to
        # it after that. Inputs are only read by this run, which is done.
        self._model._free.append(self._buffers)
        self._buffers = None
        return results

    def _check_finished(self, buffers: _RunBuffers) -> None:
        if self._megakernel is None or buffers.program is None:
            return
        if not self._megakernel.has_finished(buffers.program):
            self._model._megakernel = None
            raise MetalError(
                "the cores of the GPU waited too long for each other, so this run and those "
                "started after it have no valid result, and the state may be wrong. The model "
                "launches its kernels one by one from now on"
            )

    def timestamps(self) -> np.ndarray:
        """When each dispatch began and ended. See :meth:`.device.Started.timestamps`."""
        return self._started.timestamps()


@dataclass(frozen=True, slots=True, eq=False)
class MetalOutput:
    """A result that is still on the GPU."""

    run: MetalRun
    spec: BufferSpec
    buffer: Buffer


@dataclass(frozen=True, slots=True)
class _RunBuffers:
    """The inputs and outputs of one run. Each run that is not waited for has its own."""

    inputs: list[Buffer]
    outputs: list[Buffer]
    program: Program | None
    """What the megakernel needs, if there is one."""


@dataclass(frozen=True, slots=True)
class _Prepared:
    """Dispatches as the device takes them, and which buffer each argument is."""

    pipelines: list[Pipeline]
    """What the dispatches refer to, to keep it alive."""
    dispatches: ctypes.Array[Dispatch]
    args: list[int]


def _as_numpy(
    spec: BufferSpec, buffer: Buffer, dim_sizes: Mapping[str, int]
) -> np.ndarray:
    """The memory of an input or output, which is stored in the order of the graph."""
    shape, dtype = shape_of(spec, dim_sizes), NUMPY_DTYPES[spec.dtype]
    size = int(np.prod(shape)) * dtype.itemsize
    return buffer.memory[:size].view(dtype).reshape(shape)
