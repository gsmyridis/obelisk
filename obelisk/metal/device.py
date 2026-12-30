"""The GPU of a Mac, through ``runtime.m``.

The host side of Metal is an Objective-C interface. ``runtime.m`` wraps the few calls that a graph
needs as C functions, and this module builds it once, with the compiler of Xcode or its command line
tools, and calls it.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_int,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

__all__ = [
    "Buffer",
    "Device",
    "MetalError",
    "Pipeline",
    "Slice",
    "Started",
    "is_available",
]

_SOURCE = Path(__file__).resolve().parent / "runtime.m"
_ERROR_BYTES = 8192


class MetalError(RuntimeError):
    """Raised when Metal refuses a kernel or a run fails."""


class Dispatch(ctypes.Structure):
    """The ``Dispatch`` of ``runtime.m``."""

    _fields_ = (
        ("pipeline", c_void_p),
        ("first_arg", c_uint32),
        ("num_args", c_uint32),
        ("threadgroups", c_uint32),
        ("threads", c_uint32),
        ("threadgroup_bytes", c_uint32),
        ("waits", c_uint32),
    )


class _Slice(ctypes.Structure):
    """The ``Slice`` of ``runtime.m``."""

    _fields_ = (("buffer", c_void_p), ("offset", c_uint64))


_FUNCTIONS = {
    "obelisk_open": (c_void_p, [c_char_p]),
    "obelisk_release": (None, [c_void_p]),
    "obelisk_device_name": (None, [c_void_p, c_char_p, c_size_t]),
    "obelisk_num_cores": (c_uint32, []),
    "obelisk_compile": (
        c_int,
        [
            c_void_p,
            c_char_p,
            POINTER(c_char_p),
            c_uint32,
            POINTER(c_void_p),
            c_char_p,
        ],
    ),
    "obelisk_max_threads": (c_uint32, [c_void_p]),
    "obelisk_add_buffer": (c_void_p, [c_void_p, c_size_t, c_int, c_char_p]),
    "obelisk_contents": (c_void_p, [c_void_p]),
    "obelisk_gpu_address": (c_uint64, [c_void_p]),
    "obelisk_start": (
        c_void_p,
        [
            c_void_p,
            POINTER(Dispatch),
            c_uint32,
            POINTER(_Slice),
            POINTER(c_void_p),
            c_uint32,
            c_int,
            c_char_p,
        ],
    ),
    "obelisk_wait": (c_int, [c_void_p, POINTER(c_double), c_char_p]),
    "obelisk_timestamps": (c_int, [c_void_p, c_void_p, c_uint32, c_char_p]),
}
"""The result and the arguments of each function of ``runtime.m``."""


def is_available() -> bool:
    """Whether this machine is a Mac with an Apple GPU."""
    import platform

    return sys.platform == "darwin" and platform.machine() == "arm64"


@cache
def _library(cache_dir: Path) -> ctypes.CDLL:
    """Builds ``runtime.m`` if ``cache_dir`` does not have it, and loads it."""
    source = _SOURCE.read_bytes()
    built = cache_dir / f"metal-{hashlib.sha256(source).hexdigest()[:16]}.dylib"
    if not built.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Built aside and moved, so that another process never loads half a library.
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            output = Path(tmp) / built.name
            frameworks = ["Foundation", "Metal", "IOKit"]
            command = ["xcrun", "clang", "-O2", "-fobjc-arc", "-fvisibility=hidden"]
            command += [f"-Wl,-framework,{name}" for name in frameworks]
            command += ["-shared", str(_SOURCE), "-o", str(output)]
            try:
                done = subprocess.run(command, capture_output=True, text=True)
            except FileNotFoundError as error:
                raise MetalError(
                    "running on this GPU needs Xcode or its command line tools "
                    "(`xcode-select --install`)"
                ) from error
            if done.returncode != 0:
                raise MetalError(f"cannot build {_SOURCE.name}:\n{done.stderr[-4000:]}")
            output.replace(built)
    library = ctypes.CDLL(str(built))
    for name, (result, arguments) in _FUNCTIONS.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library


class Pipeline:
    """A compiled kernel."""

    def __init__(self, library: ctypes.CDLL, handle: int) -> None:
        self._library = library
        self.handle = handle
        self.max_threads = int(library.obelisk_max_threads(handle))

    def __del__(self) -> None:
        self._library.obelisk_release(self.handle)


class Buffer:
    """Memory that the CPU and the GPU share. It starts as zeros."""

    def __init__(self, device: Device, num_bytes: int, *, constant: bool) -> None:
        self._library = device.library
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        handle = device.library.obelisk_add_buffer(
            device.handle, num_bytes, constant, error
        )
        if handle is None:
            raise MetalError(error.value.decode())
        self.handle: int = handle
        address = device.library.obelisk_contents(handle)
        self.memory = np.frombuffer(
            (ctypes.c_uint8 * num_bytes).from_address(address), np.uint8
        )
        """Its bytes. The array must not be used after the buffer is gone."""
        self.address = int(device.library.obelisk_gpu_address(handle))
        """Where the GPU finds it."""

    def __del__(self) -> None:
        if hasattr(self, "handle"):
            self._library.obelisk_release(self.handle)


@dataclass(frozen=True, slots=True)
class Slice:
    """A buffer from some byte on, which is what a kernel gets."""

    buffer: Buffer
    offset: int = 0

    @property
    def address(self) -> int:
        """Where the GPU finds it."""
        return self.buffer.address + self.offset


class Started:
    """Dispatches that were handed to the GPU."""

    def __init__(self, library: ctypes.CDLL, handle: int, num_dispatches: int) -> None:
        self._library = library
        self._handle = handle
        self._num_dispatches = num_dispatches

    def wait(self) -> float:
        """Waits until the GPU is done.

        Returns:
            How long it took on the GPU, in seconds.

        Raises:
            MetalError: If the run failed. Its results are then not valid.
        """
        times = (c_double * 2)()
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        if self._library.obelisk_wait(self._handle, times, error):
            raise MetalError(error.value.decode())
        return float(times[1] - times[0])

    def timestamps(self) -> np.ndarray:
        """Returns when each dispatch of a timed run began and ended, in nanoseconds, as an array
        of shape ``[dispatches, 2]``. Call it after :meth:`wait`."""
        times = np.empty((self._num_dispatches, 2), np.uint64)
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        if self._library.obelisk_timestamps(
            self._handle, times.ctypes.data, self._num_dispatches, error
        ):
            raise MetalError(error.value.decode())
        return times

    def __del__(self) -> None:
        self._library.obelisk_release(self._handle)


class Device:
    """The GPU of this Mac.

    Args:
        cache_dir: Where to keep the built ``runtime.m``.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.library = _library(cache_dir)
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        handle = self.library.obelisk_open(error)
        if handle is None:
            raise MetalError(error.value.decode())
        self.handle: int = handle
        name = ctypes.create_string_buffer(256)
        self.library.obelisk_device_name(handle, name, len(name))
        self.name = name.value.decode()
        """What the system calls it, such as ``"Apple M4 Max"``."""
        self.num_cores = int(self.library.obelisk_num_cores())
        """The number of its cores."""
        if self.num_cores == 0:
            raise MetalError("the system does not say how many cores the GPU has")

    def __del__(self) -> None:
        if hasattr(self, "handle"):
            self.library.obelisk_release(self.handle)

    def compile(self, source: str, kernels: Sequence[str]) -> list[Pipeline]:
        """Compiles kernels.

        Args:
            source: Metal source.
            kernels: The names of its kernels to return.

        Raises:
            MetalError: If the source does not compile.
        """
        names = (c_char_p * len(kernels))(*(name.encode() for name in kernels))
        handles = (c_void_p * len(kernels))()
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        if self.library.obelisk_compile(
            self.handle, source.encode(), names, len(kernels), handles, error
        ):
            raise MetalError(error.value.decode())
        return [Pipeline(self.library, handle) for handle in handles if handle]

    def start(
        self,
        dispatches: ctypes.Array[Dispatch],
        args: Sequence[Slice],
        *,
        kept: Sequence[Buffer] = (),
        timed: bool = False,
    ) -> Started:
        """Starts dispatches after all that were started before.

        Args:
            dispatches: The dispatches.
            args: The arguments of all of them, one after another.
            kept: Buffers that kernels find through addresses in others.
            timed: Whether to run them one by one and record when each began and ended.

        Raises:
            MetalError: If they cannot be started.
        """
        handles = (c_void_p * len(kept))(*(buffer.handle for buffer in kept))
        slices = (_Slice * len(args))(
            *(_Slice(a.buffer.handle, a.offset) for a in args)
        )
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        handle = self.library.obelisk_start(
            self.handle,
            dispatches,
            len(dispatches),
            slices,
            handles,
            len(kept),
            timed,
            error,
        )
        if handle is None:
            raise MetalError(error.value.decode())
        return Started(self.library, handle, len(dispatches))
