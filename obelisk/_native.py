"""Bridge to the PyO3 native extension module (`obelisk._obelisk`, built from `compiler/py`)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from .types import DType, Device, DimValue, StaticDim, SymbolicDim, TensorType


class NativeLibraryError(ImportError):
    """Raised when the PyO3 extension `obelisk._obelisk` cannot be located or loaded."""


def _shared_lib_filename() -> str:
    if sys.platform == "darwin":
        return "lib_obelisk.dylib"
    if sys.platform == "win32":
        return "_obelisk.dll"
    return "lib_obelisk.so"


def _find_dev_extension() -> Path:
    env_override = os.environ.get("OBELISK_EXT_LIB")
    if env_override:
        path = Path(env_override)
        if not path.is_file():
            raise NativeLibraryError(
                f"OBELISK_EXT_LIB points to `{path}`, which does not exist"
            )
        return path

    lib_name = _shared_lib_filename()
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "target" / "debug" / lib_name,
        repo_root / "target" / "release" / lib_name,
    ]
    existing = [p for p in candidates if p.is_file()]
    if existing:
        # Pick the most recently built artifact so `cargo build` overrides stale release builds.
        return max(existing, key=lambda p: p.stat().st_mtime)

    searched = ", ".join(str(p) for p in candidates)
    raise NativeLibraryError(
        f"could not find PyO3 extension `{lib_name}` (searched: {searched}). "
        "Run `cargo build -p obelisk-py` (or `maturin develop`) from the workspace root."
    )


def _load_extension() -> ModuleType:
    # 1. Standard installed extension (e.g. `maturin develop` or pip wheel).
    try:
        from . import _obelisk as ext  # type: ignore[attr-defined]

        return ext
    except ImportError:
        pass

    # 2. Dev fallback: load Cargo's built cdylib directly without copying files.
    lib_path = _find_dev_extension()
    loader = importlib.machinery.ExtensionFileLoader("_obelisk", str(lib_path))
    spec = importlib.util.spec_from_file_location("_obelisk", str(lib_path), loader=loader)
    if spec is None or spec.loader is None:
        raise NativeLibraryError(f"failed to create module spec for `{lib_path}`")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except OSError as exc:
        raise NativeLibraryError(f"failed to load `{lib_path}`: {exc}") from exc
    return module


_EXT = _load_extension()

ObeliskError = _EXT.ObeliskError
GraphBuildError = _EXT.GraphBuildError
VerificationError = _EXT.VerificationError
CompileError = _EXT.CompileError


class NativeContext:
    """Thin typed wrapper around the PyO3 `_obelisk.NativeContext` pyclass."""

    def __init__(self) -> None:
        self._inner = _EXT.NativeContext()

    def tensor_type(self, ty: TensorType) -> int:
        dims = [
            (True, 0, dim.name) if isinstance(dim, SymbolicDim) else (False, dim.value, None)
            for dim in ty.shape
        ]
        return int(self._inner.tensor_type(dims, ty.dtype.keyword, ty.device.kind, ty.device.id))

    def read_value_type(self, value_handle: int) -> TensorType:
        raw_dims, dtype_kw, dev_kind, dev_id = self._inner.read_value_type(value_handle)
        dims: list[DimValue] = [
            SymbolicDim(sym) if is_sym else StaticDim(int(val))
            for is_sym, val, sym in raw_dims
        ]
        device = Device.gpu(int(dev_id)) if dev_kind == "gpu" else Device.cpu(int(dev_id))
        return TensorType(DType.parse(dtype_kw), dims, device)

    def create_graph(
        self,
        name: str,
        input_types: Sequence[TensorType],
        input_names: Sequence[str | None] | None = None,
    ) -> int:
        type_handles = [self.tensor_type(t) for t in input_types]
        names_arg = list(input_names) if input_names is not None else None
        return int(self._inner.create_graph(name, type_handles, names_arg))

    def get_graph_input(self, graph_handle: int, index: int) -> int:
        return int(self._inner.get_graph_input(graph_handle, index))

    def add_matmul(
        self,
        graph_handle: int,
        lhs_handle: int,
        rhs_handle: int,
        result_dtype: DType | None,
        loc_name: str | None,
    ) -> int:
        kw = result_dtype.keyword if result_dtype is not None else None
        return int(self._inner.add_matmul(graph_handle, lhs_handle, rhs_handle, kw, loc_name))

    def add_relu(self, graph_handle: int, input_handle: int, loc_name: str | None) -> int:
        return int(self._inner.add_relu(graph_handle, input_handle, loc_name))

    def set_output(self, graph_handle: int, output_handles: Sequence[int]) -> None:
        self._inner.set_output(graph_handle, list(output_handles))

    def verify_graph(self, graph_handle: int) -> None:
        self._inner.verify_graph(graph_handle)

    def print_ir(self, graph_handle: int) -> str:
        return str(self._inner.print_ir(graph_handle))

    def parse_ir(self, ir_text: str) -> int:
        return int(self._inner.parse_ir(ir_text))

    def compile_graph(self, graph_handle: int, stage: int) -> int:
        return int(self._inner.compile_graph(graph_handle, stage))

    def trace_dir(self, graph_handle: int, out_dir: str | Path) -> Path:
        path = Path(out_dir)
        self._inner.trace_dir(graph_handle, str(path))
        return path

    def emit_hopper_mojo(
        self,
        graph_handle: int,
        *,
        num_sms: int = 132,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_harness: bool = True,
        harness_sym_size: int = 1024,
    ) -> tuple[str, str, int, int, int, int, int, str, str]:
        (
            src,
            name,
            smem,
            threads,
            regs,
            tasks,
            events,
            runtime_file_name,
            runtime_source,
        ) = self._inner.emit_hopper_mojo(
            graph_handle,
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline,
            emit_harness=emit_harness,
            harness_sym_size=harness_sym_size,
        )
        return (
            str(src),
            str(name),
            int(smem),
            int(threads),
            int(regs),
            int(tasks),
            int(events),
            str(runtime_file_name),
            str(runtime_source),
        )
