"""Runs megakernels on an NVIDIA H100 or H200 and compares them with their definition:

    python -m unittest -v obelisk.tests.test_hopper

Skipped on any other machine. On a machine without the compiler, set ``OBELISK_ARTIFACTS`` to
what ``python -m obelisk.tests.test_hopper --emit DIR`` wrote on one that has it.

Each graph runs both as a megakernel and as separate kernels. If only the megakernel is
wrong, look at its events; if both are, look at the tiles.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model
from obelisk.tests import reference
from obelisk.tests.reference import from_bf16, to_bf16

type Arrays = Mapping[str, np.ndarray]

GRAPHS = ("mlp", "swiglu", "qwen3")
DIM, HIDDEN, VOCAB, MAX_SEQ_LEN, BATCH = 256, 512, 256, 64, 4


def is_hopper() -> bool:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return False
    command = [smi, "--query-gpu=name", "--format=csv,noheader"]
    names = subprocess.run(command, capture_output=True, text=True).stdout
    return "H100" in names or "H200" in names


QWEN3 = SimpleNamespace(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=VOCAB,
    rms_norm_eps=1e-6,
    rope_theta=1e6,
    tie_word_embeddings=True,
    qk_norm=True,
)


def emit(name: str) -> EmittedMojo:
    if artifacts := os.environ.get("OBELISK_ARTIFACTS"):
        return EmittedMojo.load(Path(artifacts) / name)
    from obelisk.graph import TensorType
    from obelisk.nn import (
        Linear,
        Qwen3Config,
        Qwen3ForCausalLM,
        ReLU,
        Sequential,
        SwiGLUBlock,
    )

    if name == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(**vars(QWEN3)), return_logits=True)
        graph = model.trace_decode(batch_size=BATCH, max_seq_len=MAX_SEQ_LEN, name=name)
        return graph.emit_mojo()
    block = {
        "mlp": lambda: Sequential(Linear(DIM, HIDDEN), ReLU(), Linear(HIDDEN, DIM)),
        "swiglu": lambda: SwiGLUBlock(DIM, HIDDEN),
    }[name]()
    x_type = TensorType(block.dtype, ["B", DIM], device=block.device)
    return block.trace(x_type, name=name).emit_mojo()


@unittest.skipUnless(is_hopper(), "needs an NVIDIA H100 or H200")
class HopperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        self.session = InferenceSession()

    def load(
        self, emitted: EmittedMojo, weights: Arrays, dim_sizes: Mapping[str, int]
    ) -> Iterator[tuple[str, Model]]:
        compiled = self.session.compile(emitted)
        for mode, separate in (("separate kernels", True), ("megakernel", False)):
            yield (
                mode,
                self.session.init(
                    compiled,
                    weights_registry=weights,
                    dim_sizes=dim_sizes,
                    separate_kernels=separate,
                ),
            )

    def assert_rows_close(self, got: np.ndarray, expected: np.ndarray, tol: float) -> None:
        """The tolerance scales with the RMS of a row, because dot products cancel."""
        bound = tol * np.sqrt((expected**2).mean(-1, keepdims=True)) + 1e-6
        # Written so that NaN fails.
        wrong = ~(np.abs(got - expected) <= bound)
        where = f"{wrong.sum()} of {wrong.size} elements, first {np.argwhere(wrong)[:1]}"
        self.assertFalse(wrong.any(), where)

    def check_block(
        self, name: str, define: Callable[[np.ndarray, Arrays], np.ndarray]
    ) -> None:
        emitted = emit(name)
        bits = reference.random_weights(emitted, self.rng)
        weights = {key: from_bf16(value) for key, value in bits.items()}
        # 1000 rows leave a partial tile.
        for rows in (1024, 1000):
            x = to_bf16(self.rng.uniform(-1, 1, (rows, DIM)))
            expected = define(from_bf16(x), weights)
            for mode, model in self.load(emitted, bits, {"B": rows}):
                # The second run catches Events that are not reset.
                for run in range(2):
                    with self.subTest(rows=rows, mode=mode, run=run):
                        (y,) = model.execute(x)
                        self.assert_rows_close(from_bf16(y), expected, 4e-2)

    def test_mlp(self) -> None:
        """Two GEMMs and the Events between them: the smallest megakernel."""

        def define(x: np.ndarray, w: Arrays) -> np.ndarray:
            first, second = w.values()
            return np.maximum(x @ first, 0) @ second

        self.check_block("mlp", define)

    def test_swiglu(self) -> None:
        """Adds two products that share A, a row sum, a side input and derived weights."""

        def define(x: np.ndarray, w: Arrays) -> np.ndarray:
            normed = reference.rms_norm(x, w["norm_weight"], 1e-6)
            parts = (w[f"mlp_{p}_proj_weight"] for p in ("gate", "up", "down"))
            return x + reference.swiglu(normed, *parts)

        self.check_block("swiglu", define)

    def test_qwen3_decode(self) -> None:
        """Decodes token by token, against the whole sequence computed at once. That catches
        a wrong KV cache write one step later."""
        emitted = emit("qwen3")
        bits = reference.random_weights(emitted, self.rng)
        tokens = self.rng.integers(0, VOCAB, (BATCH, 40)).astype(np.int32)
        expected = reference.qwen3_logits(QWEN3, bits, tokens)
        fixed = {**bits, **reference.rope_tables(QWEN3, MAX_SEQ_LEN)}
        for mode, model in self.load(emitted, fixed, {}):
            for pos in range(tokens.shape[1]):
                with self.subTest(mode=mode, pos=pos):
                    (logits,) = model.execute(tokens[:, pos], np.full(BATCH, pos, np.int32))
                    # On the CPU, correct bf16 rounding is up to 6.4e-2 off for this model.
                    self.assert_rows_close(from_bf16(logits), expected[:, pos], 0.12)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--emit"]:
        for graph in GRAPHS:
            emit(graph).save(Path(sys.argv[2]) / graph)
    else:
        unittest.main()
