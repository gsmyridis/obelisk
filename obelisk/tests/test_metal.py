"""Runs graphs on the GPU of a Mac and compares them with their definition:

    python -m unittest -v obelisk.tests.test_metal

Skipped on any other machine. To check every access to memory too, set ``MTL_SHADER_VALIDATION=1``.
"""

from __future__ import annotations

import gc
import unittest
from collections.abc import Iterator, Mapping

import numpy as np

from obelisk.artifact import BufferRole
from obelisk.compiler import Rewrites
from obelisk.dtype import DType
from obelisk.engine import InferenceSession
from obelisk.graph import DeviceRef, Graph, TensorType, ops
from obelisk.metal.artifact import EmittedMetal
from obelisk.metal.device import MetalError, is_available
from obelisk.metal.megakernel import _PROGRESS_BYTES
from obelisk.metal.model import MetalModel, MetalOutput
from obelisk.pipelines.architectures.decoder_common import CausalLM
from obelisk.pipelines.architectures.dory2 import Dory2ForCausalLM
from obelisk.pipelines.architectures.dory2.weight_adapters import convert_state_dict
from obelisk.pipelines.architectures.gpt_oss import GptOssForCausalLM
from obelisk.pipelines.architectures.llama3 import Llama3ForCausalLM
from obelisk.pipelines.architectures.qwen3 import Qwen3ForCausalLM
from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5ForCausalLM
from obelisk.pipelines.architectures.qwen3_5.weight_adapters import _pairs_first
from obelisk.tests import graphs, reference
from obelisk.tests.graphs import (
    BATCH,
    DORY2,
    GPT_OSS,
    LLAMA3,
    MAX_SEQ_LEN,
    QWEN3_4BIT,
    QWEN3_5,
    Arrays,
    trace,
)
from obelisk.tests.reference import from_bf16, to_bf16


@unittest.skipUnless(is_available(), "needs a Mac with Apple silicon")
class MetalTests(graphs.GraphChecks[EmittedMetal]):
    session: InferenceSession

    @classmethod
    def setUpClass(cls) -> None:
        cls.session = InferenceSession()

    def emit(self, name: str) -> EmittedMetal:
        self.name = name
        return trace(name).emit_metal()

    def load(
        self, emitted: EmittedMetal, weights: Arrays, dim_sizes: Mapping[str, int]
    ) -> Iterator[tuple[str, MetalModel]]:
        # Without the rewrites, norms multiply inside a sum, and no weight is derived.
        rewrites = Rewrites(hoist_scales=False, fold_weight_scales=False)
        as_traced = trace(self.name).emit_metal(rewrites=rewrites)
        for mode, graph in (("rewritten", emitted), ("as traced", as_traced)):
            compiled = self.session.compile(graph)
            yield (
                mode,
                self.session.init(
                    compiled, weights_registry=weights, dim_sizes=dim_sizes
                ),
            )

    def test_affine4_decode(self) -> None:
        """4-bit weights with offsets, in both kinds of kernels that multiply them: in tiles for a
        batch, of which half is empty here, and in lanes for one row."""
        for name, batch in (("qwen3_4bit", BATCH), ("qwen3_4bit_alone", 1)):
            self.check_decode(name, QWEN3_4BIT, batch=batch)

    def random_weights(self, lm: CausalLM, emitted: EmittedMetal) -> Arrays:
        """Values for everything that a decode step reads and that no other step writes."""
        config = lm.config
        if isinstance(lm, Dory2ForCausalLM):
            checkpoint = reference.random_dory2(lm.config, self.rng)
            return convert_state_dict(checkpoint, lm.config, max_seq_len=MAX_SEQ_LEN)
        cos, sin = config.rope_tables(MAX_SEQ_LEN)
        return {**reference.random_weights(emitted, self.rng), "cos": cos, "sin": sin}

    def test_dory2_decode(self) -> None:
        """Adds loops, whose layers share weights but not states, attention without rotation, and
        reshapes around norms. It starts from a checkpoint, to catch a conversion that mixes up
        parts of the same shape."""
        lm = Dory2ForCausalLM(DORY2, return_logits=True)
        checkpoint = reference.random_dory2(DORY2, self.rng)
        weights = convert_state_dict(checkpoint, DORY2, max_seq_len=MAX_SEQ_LEN)
        tokens = self.rng.integers(0, graphs.VOCAB, (BATCH, 40), np.int32)
        expected = [reference.dory2_logits(DORY2, checkpoint, row) for row in tokens]
        graph = lm.trace_decode(batch_size=BATCH, max_seq_len=MAX_SEQ_LEN)
        compiled = self.session.compile(graph.emit_metal())
        model = self.session.init(compiled, weights_registry=weights)
        for pos, column in enumerate(tokens.T):
            (logits,) = model.execute(column, np.full(BATCH, pos, np.int32))
            with self.subTest(pos=pos):
                reference.assert_rows_close(
                    from_bf16(logits), np.stack([rows[pos] for rows in expected]), 0.12
                )

    def test_prefill(self) -> None:
        """Catches chunks that leave other caches or predict another token than their tokens one
        by one: with experts in groups of 8 and of 16, a window that is shorter than a chunk, a last
        chunk that is not full, and chunks of all sequences at once."""
        models: list[tuple[CausalLM, int]] = [
            (GptOssForCausalLM(GPT_OSS, return_logits=True), 32),
            (GptOssForCausalLM(GPT_OSS, return_logits=True), 64),
            (Qwen3ForCausalLM(QWEN3_4BIT, return_logits=True), 32),
            (Llama3ForCausalLM(LLAMA3, return_logits=True), 32),
            (Qwen3_5ForCausalLM(QWEN3_5, return_logits=True), 32),
            (Dory2ForCausalLM(DORY2, return_logits=True), 32),
        ]
        length = 45
        for lm, size in models:
            config = lm.config
            decode = lm.trace_decode(batch_size=BATCH, max_seq_len=MAX_SEQ_LEN)
            emitted = decode.emit_metal()
            weights = self.random_weights(lm, emitted)
            compiled = self.session.compile(emitted)
            one_by_one, *read_in_chunks = (
                self.session.init(compiled, weights_registry=weights) for _ in range(3)
            )
            tokens = self.rng.integers(0, graphs.VOCAB, (BATCH, length), np.int32)
            for pos in range(length):
                (expected,) = one_by_one.execute(
                    tokens[:, pos], np.full(BATCH, pos, np.int32)
                )

            for at_once, model in zip((1, BATCH), read_in_chunks, strict=True):
                graph = lm.trace_prefill(
                    chunk_size=size, batch_size=at_once, max_seq_len=MAX_SEQ_LEN
                )
                prefill = self.session.init(
                    self.session.compile(graph.emit_metal()), shared_with=model
                )
                results = []
                for sequence in range(0, BATCH, at_once):
                    prompts = tokens[sequence : sequence + at_once]
                    for begin in range(0, length, size):
                        places = np.minimum(np.arange(begin, begin + size), length - 1)
                        last = min(size, length - begin) - 1
                        (logits,) = prefill.execute(
                            prompts[:, places].reshape(-1),
                            np.tile(places, at_once).astype(np.int32),
                            (np.arange(at_once) * size + last).astype(np.int32),
                            sequence=sequence,
                        )
                    results.append(from_bf16(logits))
                with self.subTest(
                    model=config.architecture, size=size, at_once=at_once
                ):
                    reference.assert_rows_close(
                        np.concatenate(results), from_bf16(expected), 0.12
                    )
                self.check_states(model, one_by_one, emitted, length)

    def check_states(
        self, got: MetalModel, want: MetalModel, emitted: EmittedMetal, length: int
    ) -> None:
        """Compares the states of two models after ``length`` tokens."""
        for state in (b for b in emitted.buffers if b.role is BufferRole.STATE):
            # What a cache has after the tokens was never written.
            is_cache = state.shape[1] == MAX_SEQ_LEN
            rows = BATCH * length if is_cache else BATCH
            values = [
                (x if x.dtype == np.float32 else from_bf16(x)).reshape(rows, -1)
                for x in (m.read(state.name)[:, :length] for m in (got, want))
            ]
            with self.subTest(state=state.name):
                reference.assert_rows_close(values[0], values[1], 0.12)

    def test_gated_delta(self) -> None:
        """Catches a recurrence that is not its definition, or continues an earlier sequence."""
        # The first are the sizes of a Gated DeltaNet, and the others those of a DeltaProduct, whose
        # heads are smaller than the blocks in which keys are normalized.
        for key_dim, value_dim, updates in ((128, 128, 1), (64, 32, 3)):
            with self.subTest(updates=updates):
                self.check_gated_delta(key_dim, value_dim, updates)

    def check_gated_delta(self, key_dim: int, value_dim: int, updates: int) -> None:
        heads, key_heads, length, eps = 4, 2, 6, 1e-6
        mixed = (updates + 1) * key_heads * key_dim + updates * heads * value_dim
        columns = mixed + (updates + 1) * heads

        def gpu(*shape: int, dtype: DType = DType.bfloat16) -> TensorType:
            return TensorType(dtype, shape, DeviceRef.GPU())

        types = {
            "projections": gpu(BATCH, columns),
            "conv": gpu(mixed, 4),
            "history": gpu(BATCH, 3, mixed),
            "state": gpu(BATCH, heads, value_dim, key_dim, dtype=DType.float32),
            "decay_log": gpu(heads),
            "decay_bias": gpu(heads),
            "pos": gpu(BATCH, dtype=DType.int32),
        }
        with Graph("remember", list(types.values())) as graph:
            graph.output(ops.gated_delta(*graph.inputs, eps=eps))
        emitted = graph.emit_metal()
        names = dict(zip(types, (b.name for b in emitted.buffers), strict=False))
        fixed = {
            name: to_bf16(self.rng.uniform(-1, 1, [int(d) for d in types[name].shape]))
            for name in ("conv", "decay_log", "decay_bias")
        }
        model = self.session.init(
            self.session.compile(emitted),
            weights_registry={names[name]: bits for name, bits in fixed.items()},
        )
        shape = (2, length, BATCH, columns)
        rows = to_bf16(self.rng.uniform(-2, 2, shape))
        # The second sequence finds what the first one left behind.
        for sequences in rows:
            results = [
                from_bf16(model.execute(x, np.full(BATCH, pos, np.int32))[0])
                for pos, x in enumerate(sequences)
            ]
            state = model.read(names["state"])
            for row in range(BATCH):
                expected, expected_state = reference.gated_delta(
                    from_bf16(sequences[:, row]),
                    *(from_bf16(bits) for bits in fixed.values()),
                    key_heads=key_heads,
                    key_dim=key_dim,
                    value_dim=value_dim,
                    updates=updates,
                    eps=eps,
                )
                got = np.stack([result[row] for result in results])
                reference.assert_rows_close(got, expected, 0.05)
                reference.assert_rows_close(state[row], expected_state, 1e-3)

    def test_partial_rotation(self) -> None:
        """Catches heads whose rotated elements do not meet the angles that they need."""
        order = _pairs_first(256, 64)
        np.testing.assert_array_equal(np.sort(order), np.arange(256))
        np.testing.assert_array_equal(order[:32], np.arange(32))
        np.testing.assert_array_equal(order[128:160], np.arange(32, 64))

    def test_chained_runs(self) -> None:
        """Catches races, which show as bits that differ from run to run, and runs that read the
        output of the one before too early."""
        lm = GptOssForCausalLM(GPT_OSS)
        graph = lm.trace_decode(batch_size=BATCH, max_seq_len=MAX_SEQ_LEN)
        emitted = graph.emit_metal()
        cos, sin = GPT_OSS.rope_tables(MAX_SEQ_LEN)
        bits = reference.random_weights(emitted, self.rng)
        weights = {**bits, "cos": cos, "sin": sin}
        caches = [b.name for b in emitted.buffers if b.role is BufferRole.STATE]
        results = []
        for waits in (True, False, False):
            compiled = self.session.compile(emitted)
            model = self.session.init(compiled, weights_registry=weights)
            tokens: np.ndarray | MetalOutput = np.arange(BATCH, dtype=np.int32)
            runs = []
            for pos in range(MAX_SEQ_LEN):
                runs.append(model.start(tokens, np.full(BATCH, pos, np.int32)))
                tokens = runs[-1].wait()[0] if waits else runs[-1].outputs[0]
            if not waits:
                runs[-1].wait()
            results.append([model.read(name) for name in caches])
        for other in results[1:]:
            for expected, got in zip(results[0], other, strict=True):
                np.testing.assert_array_equal(got, expected)

    def test_dropped_during_run(self) -> None:
        """Catches memory that is freed while the GPU uses it, and native objects that are released
        in the wrong order when the cycle of a model and its last run is collected."""
        emitted = trace("mlp").emit_metal()
        weights = reference.random_weights(emitted, self.rng)
        for _ in range(20):
            compiled = self.session.compile(emitted)
            model = self.session.init(
                compiled, weights_registry=weights, dim_sizes={"B": 1024}
            )
            model.start(np.zeros((1024, graphs.DIM), np.uint16))
            del model
            gc.collect()

    def test_core_that_never_arrives(self) -> None:
        """Catches a wait without an end, which would freeze the display, and results of a failed
        run that are taken for valid ones."""
        emitted = trace("mlp").emit_metal()
        weights = reference.random_weights(emitted, self.rng)
        compiled = self.session.compile(emitted)
        model = self.session.init(
            compiled, weights_registry=weights, dim_sizes={"B": 1024}
        )
        x = self.rng.integers(0x3F00, 0x4000, (1024, graphs.DIM), np.uint16)
        expected = model.execute(x)[0]
        # The others wait for steps that core 1 believes to be far ahead.
        progress = model._progress.memory.view(np.uint32)
        progress[_PROGRESS_BYTES // 4] -= 1000
        failed, after = model.start(x), model.start(x)
        for run in (failed, after):
            with self.assertRaises(MetalError):
                run.wait()
        np.testing.assert_array_equal(model.execute(x)[0], expected)


if __name__ == "__main__":
    unittest.main()
