"""MetalRT, through the C interface that its makers publish with the engine.

    python -m mac.drivers.metalrt --model NAME --snapshot DIR --batch 1 --max-len N

It takes and returns text, so prompts are decoded and results are encoded again. The end of a text
is ignored, as for the other engines.

The weights are its makers' own copies, because it does not read those of MLX. They have the same
codes, scales and offsets, with names and an order of their own.
"""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from ..paths import ENVS
from .protocol import Decoded, arguments, serve

VERSION = "0.2.1"
LIBRARY = ENVS / "metalrt" / f"metalrt-v{VERSION}-macos-arm64" / "libmetalrt.dylib"
MODELS = ENVS / "metalrt" / "models"


class _Result(ctypes.Structure):
    """`MetalRTResult` in `metalrt_c_api.h`."""

    _fields_ = [
        ("text", ctypes.c_char_p),
        ("thinking", ctypes.c_char_p),
        ("response", ctypes.c_char_p),
        ("prompt_tokens", ctypes.c_int),
        ("generated_tokens", ctypes.c_int),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("tps", ctypes.c_double),
    ]


class _Options(ctypes.Structure):
    """`MetalRTOptions` in `metalrt_c_api.h`."""

    _fields_ = [
        ("max_tokens", ctypes.c_int),
        ("top_k", ctypes.c_int),
        ("temperature", ctypes.c_float),
        ("think", ctypes.c_bool),
        ("reset_cache", ctypes.c_bool),
        ("ignore_eos", ctypes.c_bool),
    ]


_ON_PIECE = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_char_p, ctypes.c_void_p)


def _library() -> ctypes.CDLL:
    library = ctypes.CDLL(str(LIBRARY))
    library.metalrt_create.restype = ctypes.c_void_p
    library.metalrt_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    library.metalrt_load.restype = ctypes.c_bool
    library.metalrt_count_tokens.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    library.metalrt_context_size.argtypes = [ctypes.c_void_p]
    generate = library.metalrt_generate_raw_stream
    generate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _ON_PIECE]
    generate.argtypes += [ctypes.c_void_p, ctypes.POINTER(_Options)]
    generate.restype = _Result
    library.metalrt_free_result.argtypes = [_Result]
    library.metalrt_free_result.restype = None
    return library


class MetalRTDecoder:
    """A model that MetalRT loaded."""

    def __init__(self, model: str, snapshot: Path) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(snapshot)
        self._library = _library()
        # It looks for its kernels in the current directory, and fails without a message.
        os.chdir(LIBRARY.parent)
        self._handle = self._library.metalrt_create()
        weights = MODELS / model.replace("/", "--")
        if not self._library.metalrt_load(self._handle, str(weights).encode()):
            raise RuntimeError(f"MetalRT cannot load {weights}")

    def describe(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "context": self._library.metalrt_context_size(self._handle),
        }

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        (prompt,) = prompts
        text = self._tokenizer.decode(prompt).encode()
        arrivals: list[float] = []

        def on_piece(piece: bytes, _: int) -> bool:
            arrivals.append(time.perf_counter() - started)
            return True

        options = _Options(new_tokens, 1, 0.0, False, True, True)
        started = time.perf_counter()
        result = self._library.metalrt_generate_raw_stream(
            self._handle, text, _ON_PIECE(on_piece), None, options
        )
        total = time.perf_counter() - started
        generated, count = result.text.decode(errors="replace"), result.generated_tokens
        own = {
            "prompt_tokens": result.prompt_tokens,
            "prefill_ms": result.prefill_ms,
            "decode_ms": result.decode_ms,
            "tps": result.tps,
        }
        self._library.metalrt_free_result(result)
        if count != new_tokens:
            raise RuntimeError(f"asked for {new_tokens} tokens, got {count}")
        self.last = own | {"total_ms": total * 1e3, "pieces": len(arrivals)}
        tokens = self._tokenizer.encode(generated, add_special_tokens=False)
        return Decoded([tokens], arrivals)


if __name__ == "__main__":
    args = arguments().parse_args()
    serve(MetalRTDecoder(args.model, args.snapshot))
