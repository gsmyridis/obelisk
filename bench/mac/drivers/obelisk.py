"""Obelisk's Metal graphs.

python -m mac.drivers.obelisk --model NAME --snapshot DIR --batch B --max-len N
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from obelisk import affine4
from obelisk.compiler import Rewrites
from obelisk.engine import InferenceSession
from obelisk.metal.model import MetalModel, MetalRun

from harness.engines.obelisk_driver import AlignedSequences, predict
from harness.engines.obelisk_weights import (
    ARCHITECTURES,
    RegroupedCheckpoint,
    SafetensorsCheckpoint,
)
from machine.compile_megakernels import MODELS, compiler_revision

from .protocol import Decoded, arguments, serve

CHUNK_SIZES = (512, 64)
"""Tokens of a prompt that one run reads, largest first. A smaller size wastes less on what fills up
the last chunk, and each is one more kernel to compile. Runs of the last size read all prompts at
once, because few rows do not keep the GPU busy."""


def load(
    model: str,
    snapshot: Path,
    batch: int,
    max_len: int,
    rewrites: Rewrites = Rewrites(),
) -> MetalModel:
    """Compiles the decode graph of a checkpoint, and loads it with its weights."""
    module = MODELS[model]
    config = json.loads((snapshot / "config.json").read_text())
    checkpoint: Mapping[str, np.ndarray] = SafetensorsCheckpoint(snapshot)
    quantization = config.get("quantization", {})
    if (group_size := quantization.get("group_size", affine4.GROUP)) > affine4.GROUP:
        checkpoint = RegroupedCheckpoint(checkpoint, group_size=group_size)
        config["quantization"] = quantization | {"group_size": affine4.GROUP}
    module.config.check_checkpoint(config)
    graph = module.trace_decode(batch_size=batch, max_seq_len=max_len)
    emitted = graph.emit_metal(rewrites=rewrites)
    _, adapter = ARCHITECTURES[module.config.architecture]
    weights = adapter.convert_state_dict(checkpoint, module.config, max_seq_len=max_len)
    session = InferenceSession()
    return session.init(session.compile(emitted), weights_registry=weights)


class Prefill:
    """The graphs that read prompts into the KV caches of a decode graph."""

    def __init__(
        self, model: str, batch: int, max_len: int, decode: MetalModel
    ) -> None:
        module, session = MODELS[model], InferenceSession()
        self.batch = batch
        self.models = {}
        for size in CHUNK_SIZES:
            graph = module.trace_prefill(
                chunk_size=size, batch_size=self._prompts(size), max_seq_len=max_len
            )
            compiled = session.compile(graph.emit_metal())
            self.models[size] = session.init(compiled, shared_with=decode)

    def _prompts(self, size: int) -> int:
        """How many prompts a run with chunks of ``size`` tokens reads."""
        return self.batch if size == CHUNK_SIZES[-1] else 1

    def start(self, prompts: list[list[int]]) -> list[MetalRun]:
        """Starts reading the prompts, which have the same length, and returns the runs whose
        results are the tokens after them."""
        tokens = np.array(prompts, np.int32)
        length, begin = tokens.shape[1], 0
        runs = []
        while begin < length:
            left = length - begin
            size = next((s for s in CHUNK_SIZES if s <= left), CHUNK_SIZES[-1])
            count = self._prompts(size)
            # Copies of the last token fill up the last chunk.
            positions = np.minimum(np.arange(begin, begin + size), length - 1)
            last = np.arange(count) * size + min(size, left) - 1
            runs = [
                self.models[size].start(
                    tokens[i : i + count, positions].reshape(-1),
                    np.tile(positions, count).astype(np.int32),
                    last.astype(np.int32),
                    sequence=i,
                )
                for i in range(0, self.batch, count)
            ]
            begin += size
        return runs


class ObeliskDecoder:
    """The decode graph of one batch size, and the graphs that read prompts for it."""

    def __init__(self, model: str, snapshot: Path, batch: int, max_len: int) -> None:
        self.model = load(model, snapshot, batch, max_len)
        self.prefill = Prefill(model, batch, max_len, self.model)

    def describe(self) -> dict[str, Any]:
        return {"version": compiler_revision(), "prompt": "chunks"}

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        started = time.perf_counter()
        reading = self.prefill.start(prompts)
        first = np.concatenate([run.wait()[0] for run in reading])
        tokens, arrivals = [first], [time.perf_counter() - started]
        gpu = [sum(run.gpu_seconds or 0.0 for run in reading)]
        ends = np.array([len(p) for p in prompts], np.int32)
        run = self.model.start(first, ends) if new_tokens > 1 else None
        for step in range(1, new_tokens):
            assert run is not None
            # Each step starts before the host has the tokens of the one before.
            following: MetalRun | None = None
            if step + 1 < new_tokens:
                following = self.model.start(run.outputs[0], ends + np.int32(step))
            (new,) = run.wait()
            tokens.append(new)
            arrivals.append(time.perf_counter() - started)
            assert run.gpu_seconds is not None
            gpu.append(run.gpu_seconds)
            run = following
        return Decoded(np.stack(tokens, 1).tolist(), arrivals, gpu)

    def predict(self, sequences: list[list[int]]) -> list[list[int]]:
        """The most likely token after every position of each sequence."""
        given = AlignedSequences.of([np.array(s, np.int32) for s in sequences])
        return [tokens.tolist() for tokens in predict(self.model, given)]


if __name__ == "__main__":
    args = arguments().parse_args()
    serve(ObeliskDecoder(args.model, args.snapshot, args.batch, args.max_len))
