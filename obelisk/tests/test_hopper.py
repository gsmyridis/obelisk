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

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model
from obelisk.graph import TensorType
from obelisk.nn import Linear, ReLU, Sequential, SwiGLUBlock, rope_tables
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM
from obelisk.tests import reference
from obelisk.tests.reference import from_bf16, to_bf16

type Arrays = Mapping[str, np.ndarray]

GRAPHS = ("mlp", "swiglu", "qwen3")
DIM, HIDDEN, VOCAB, MAX_SEQ_LEN, BATCH = 256, 512, 256, 64, 4


def is_hopper() -> bool:
    """Whether this machine has a GPU that emitted megakernels run on."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return False
    command = [smi, "--query-gpu=name", "--format=csv,noheader"]
    names = subprocess.run(command, capture_output=True, text=True).stdout
    return "H100" in names or "H200" in names


QWEN3 = Qwen3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=VOCAB,
)


def emit(name: str) -> EmittedMojo:
    """Compiles one of ``GRAPHS``, or loads it if ``OBELISK_ARTIFACTS`` is set."""
    if artifacts := os.environ.get("OBELISK_ARTIFACTS"):
        return EmittedMojo.load(Path(artifacts) / name)
    if name == "qwen3":
        model = Qwen3ForCausalLM(QWEN3, return_logits=True)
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
            model = self.session.init(
                compiled,
                weights_registry=weights,
                dim_sizes=dim_sizes,
                separate_kernels=separate,
            )
            # The PTX audit cannot see this: the driver allocates registers after it.
            for kernel in model.kernels():
                with self.subTest(kernel=kernel):
                    self.assertEqual(kernel.spilled_bytes, 0)
            yield mode, model

    def check_block(
        self, name: str, define: Callable[[np.ndarray, Arrays], np.ndarray]
    ) -> None:
        emitted = emit(name)
        bits = reference.random_weights(emitted, self.rng)
        # 1000 rows leave a partial tile.
        for rows in (1024, 1000):
            x = to_bf16(self.rng.uniform(-1, 1, (rows, DIM)))
            expected = define(from_bf16(x), bits)
            for mode, model in self.load(emitted, bits, {"B": rows}):
                # The second run catches Events that are not reset.
                for run in range(2):
                    with self.subTest(rows=rows, mode=mode, run=run):
                        (y,) = model.execute(x)
                        reference.assert_rows_close(from_bf16(y), expected, 4e-2)

    def test_mlp(self) -> None:
        """Two GEMMs and the Events between them: the smallest megakernel."""

        def define(x: np.ndarray, w: Arrays) -> np.ndarray:
            first, second = map(from_bf16, w.values())
            return np.maximum(x @ first, 0) @ second

        self.check_block("mlp", define)

    def test_swiglu(self) -> None:
        """Adds two products that share A, a row sum, a side input and derived weights."""

        def define(x: np.ndarray, w: Arrays) -> np.ndarray:
            return reference.swiglu_block(x, w, eps=1e-6)

        self.check_block("swiglu", define)

    def test_qwen3_decode(self) -> None:
        """Decodes token by token, against the whole sequence computed at once. That catches
        a wrong KV cache write one step later."""
        emitted = emit("qwen3")
        bits = reference.random_weights(emitted, self.rng)
        tokens = self.rng.integers(0, VOCAB, (BATCH, 40)).astype(np.int32)
        expected = reference.qwen3_logits(QWEN3, bits, tokens)
        cos, sin = rope_tables(MAX_SEQ_LEN, QWEN3.head_dim, QWEN3.rope_theta)
        fixed = {**bits, "cos": cos, "sin": sin}
        for mode, model in self.load(emitted, fixed, {}):
            for pos in range(tokens.shape[1]):
                with self.subTest(mode=mode, pos=pos):
                    (logits,) = model.execute(
                        tokens[:, pos], np.full(BATCH, pos, np.int32)
                    )
                    # On the CPU, correct bf16 rounding is up to 6.4e-2 off for this model.
                    reference.assert_rows_close(
                        from_bf16(logits), expected[:, pos], 0.12
                    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--emit"]:
        for graph in GRAPHS:
            emit(graph).save(Path(sys.argv[2]) / graph)
    else:
        unittest.main()
