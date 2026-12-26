"""Loads the compiler: the extension module ``_obelisk``, built from ``compiler/py``.

``_native.pyi`` documents what it provides. Importing this module loads the compiler, which
GPU machines do not have. So the rest of the package only imports it inside the functions
that need it.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from .errors import NativeLibraryError


def _load_extension() -> ModuleType:
    """Returns the extension at ``$OBELISK_EXT_LIB``, or else the installed one, or else the
    one that Cargo built last."""
    if override := os.environ.get("OBELISK_EXT_LIB"):
        path = Path(override)
        if not path.is_file():
            raise NativeLibraryError(
                f"OBELISK_EXT_LIB points to `{path}`, which does not exist"
            )
        return _load_library(path)
    if importlib.util.find_spec("obelisk._obelisk") is None:
        return _load_library(_find_cargo_build())
    try:
        from . import _obelisk  # type: ignore[attr-defined]
    except ImportError as error:
        raise NativeLibraryError(
            f"the installed compiler cannot be loaded: {error}"
        ) from error
    return _obelisk


def _load_library(path: Path) -> ModuleType:
    loader = importlib.machinery.ExtensionFileLoader("_obelisk", str(path))
    spec = importlib.util.spec_from_file_location("_obelisk", path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    try:
        loader.exec_module(module)
    except (ImportError, OSError) as error:
        raise NativeLibraryError(f"failed to load `{path}`: {error}") from error
    return module


def _find_cargo_build() -> Path:
    """Returns the newest library in ``target/``."""
    names = {"darwin": "lib_obelisk.dylib", "win32": "_obelisk.dll"}
    name = names.get(sys.platform, "lib_obelisk.so")
    target = Path(__file__).resolve().parent.parent / "target"
    candidates = [target / profile / name for profile in ("debug", "release")]
    built = [path for path in candidates if path.is_file()]
    if not built:
        raise NativeLibraryError(
            f"could not find the compiler (searched {', '.join(map(str, candidates))}). "
            "Run `cargo build -p obelisk-py` or `maturin develop` in the repository."
        )
    # The newest, so that a debug build is not shadowed by an older release build.
    return max(built, key=lambda path: path.stat().st_mtime)


NativeContext = _load_extension().NativeContext
