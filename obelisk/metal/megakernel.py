"""Launches all kernels of a graph at once, as ``runtime/megakernel.metal`` describes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .artifact import DispatchSpec
from .device import Buffer, Device, Dispatch, Pipeline, Slice, Started

__all__ = ["KERNEL", "Megakernel", "Program", "add_progress"]

KERNEL = "megakernel"
"""The name of the kernel in the source."""

_MAX_ARGS = 12
_STAGE = np.dtype(
    [
        ("kernel", np.uint32),
        ("num_simdgroups", np.uint32),
        ("waits", np.uint32),
        ("unused", np.uint32),
        ("args", np.uint64, _MAX_ARGS),
    ]
)
"""The ``Stage`` of the source."""

_END_OF_PROGRAM = 0xFFFFFFFF
_PROGRESS_BYTES = 128
"""What the progress of one core takes."""


@dataclass(frozen=True, slots=True)
class Program:
    """What one run gives the megakernel. Runs that overlap have different ones."""

    stages: Buffer
    finished: Buffer
    """How many cores got to the end."""


def add_progress(device: Device) -> Buffer:
    """Allocates what the cores tell each other with.

    Every megakernel that shares buffers with others writes to the same one, so Metal runs them in
    the order in which they are started.
    """
    return Buffer(device, (device.num_cores + 1) * _PROGRESS_BYTES, constant=False)


class Megakernel:
    """A dispatch that computes what a list of dispatches does.

    Args:
        device: The GPU.
        pipeline: The compiled kernel.
        specs: The dispatches.
        buffers: The buffers that they number, or ``None`` for those that each run has of its own.
        progress: What :func:`add_progress` returned.

    Raises:
        ValueError: If a kernel has more arguments than a stage has room for.
    """

    def __init__(
        self,
        device: Device,
        pipeline: Pipeline,
        specs: Sequence[DispatchSpec],
        buffers: Sequence[Buffer | None],
        progress: Buffer,
    ) -> None:
        self._device = device
        self._pipeline = pipeline
        used = sorted({i for spec in specs for i in spec.buffers})
        self._kept = [b for b in (buffers[i] for i in used) if b is not None]
        # A kernel for which too few registers are left gets fewer SIMD groups.
        most = max(spec.simdgroups for spec in specs)
        num_simdgroups = min(most, pipeline.max_threads // 32)
        self._stages = np.zeros(len(specs) + 1, _STAGE)
        self._stages[-1]["kernel"] = _END_OF_PROGRAM
        self._places: dict[int, list[tuple[int, int]]] = {}
        for at, (stage, spec) in enumerate(zip(self._stages, specs, strict=False)):
            if len(spec.buffers) > _MAX_ARGS:
                raise ValueError(
                    f"kernel {spec.kernel} has more than {_MAX_ARGS} arguments"
                )
            stage["kernel"] = spec.kernel
            stage["num_simdgroups"] = min(spec.simdgroups, num_simdgroups)
            stage["waits"] = spec.waits
            for arg, i in enumerate(spec.buffers):
                buffer = buffers[i]
                if buffer is None:
                    self._places.setdefault(i, []).append((at, arg))
                else:
                    stage["args"][arg] = buffer.address
        self._progress = progress
        self._dispatch = (Dispatch * 1)()
        self._dispatch[0] = Dispatch(
            pipeline=pipeline.handle,
            first_arg=0,
            num_args=3,
            threadgroups=device.num_cores,
            threads=num_simdgroups * 32,
            threadgroup_bytes=max(spec.threadgroup_bytes for spec in specs),
            waits=False,
        )

    def add_program(self) -> Program:
        """Allocates what a run needs."""
        stages = Buffer(self._device, self._stages.nbytes, constant=False)
        stages.memory[:] = self._stages.view(np.uint8)
        return Program(stages, Buffer(self._device, 4, constant=False))

    def start(self, program: Program, bound: Mapping[int, Slice]) -> Started:
        """Starts a run.

        Args:
            program: What no other run uses at the same time.
            bound: What this run has of its own.
        """
        stages = program.stages.memory.view(_STAGE)
        for i, places in self._places.items():
            for at, arg in places:
                stages["args"][at, arg] = bound[i].address
        program.finished.memory[:] = 0
        args = [Slice(b) for b in (program.stages, self._progress, program.finished)]
        kept = [*self._kept, *(slice.buffer for slice in bound.values())]
        return self._device.start(self._dispatch, args, kept=kept)

    def has_finished(self, program: Program) -> bool:
        """Whether a run that is over got to its end on all cores."""
        finished = int(program.finished.memory.view(np.uint32)[0])
        return finished == self._device.num_cores
