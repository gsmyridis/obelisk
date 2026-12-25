"""Loads the compiler: the extension module ``_obelisk``, built from ``compiler/py``.

``_native.pyi`` documents what it provides.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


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
    spec = importlib.util.spec_from_file_location(
        "_obelisk", str(lib_path), loader=loader
    )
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

NativeContext = _EXT.NativeContext
