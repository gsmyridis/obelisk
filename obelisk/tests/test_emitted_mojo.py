"""Runs emitted Mojo on any machine that has `mojo` on `PATH`:

    pixi run python -m unittest obelisk.tests.test_emitted_mojo

The CPU reference of each graph is compared with its definition in numpy, and the kernels are
cross-compiled for every target. The attention, argmax and gather kernels use no tensor cores,
so they run on this machine's GPU if it has one. Only `test_megakernels.py`, on an H100 or B200,
runs whole megakernels.

With `OBELISK_PTXAS=<ptxas>` the kernels are also assembled, which shows spilled registers and
ignored register limits.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from functools import partial
from pathlib import Path

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.compiler import MOJO_TARGETS, Target
from obelisk.engine import InferenceSession
from obelisk.graph import Graph, TensorType
from obelisk.nn import (
    Linear,
    Module,
    ReLU,
    RMSNorm,
    Sequential,
    SwiGLUBlock,
    rope_tables,
)
from obelisk.pipelines.architectures.decoder_common import DecoderForCausalLM
from obelisk.pipelines.architectures.gpt_oss import (
    GptOssConfig,
    GptOssForCausalLM,
    GptOssMixtureOfExperts,
)
from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM
from obelisk.tensor import Tensor
from obelisk.tests import reference
from obelisk.tests.mojo_host import (
    MOJO,
    TESTS_DIR,
    audit_ptx,
    run_mojo,
    run_reference,
)
from obelisk.tests.reference import from_bf16, to_bf16

DIM, HIDDEN, MAX_SEQ_LEN = 256, 512, 16
LONG_MAX_SEQ_LEN = 32768
"""Long enough for every part of a row to stream the KV cache on Blackwell."""

QWEN3 = Qwen3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=256,
)
# Groups of 3 and other head sizes than Qwen3's, as in Llama-3.2-3B.
LLAMA3 = Llama3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=1,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=128,
    vocab_size=256,
    tie_word_embeddings=True,
    rope_scaling=Llama3Config.llama3_2_3b().rope_scaling,
)
# Groups of 8, as in GPT-OSS 20B, and one layer of each kind. The window is shorter than the
# sequence that the tests decode. As in GPT-OSS 20B, the last of the groups in which 4-bit weights
# are stored is not full.
GPT_OSS = GptOssConfig(
    hidden_size=DIM,
    intermediate_size=DIM + 64,
    num_hidden_layers=2,
    num_attention_heads=16,
    num_key_value_heads=2,
    vocab_size=256,
    layer_types=("sliding_attention", "full_attention"),
    sliding_window=3,
    num_local_experts=8,
)


ACCELERATORS = {Target.HOPPER: "sm_90", Target.BLACKWELL: "sm_100"}
"""What Mojo calls the GPU of each target."""


class _ResidualBlock(Module[[Tensor], Tensor]):
    """``x + mlp(norm(x))``."""

    def __init__(self, mlp: GptOssMixtureOfExperts, norm: RMSNorm) -> None:
        self.mlp = mlp
        self.norm = norm

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(self.norm(x))


@unittest.skipIf(MOJO is None, "mojo is not on PATH; use `pixi run`")
class EmittedMojoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)

    def test_swiglu(self) -> None:
        """Catches a rewrite, an epilogue or an init step that computes something else, e.g.
        SiLU on the wrong branch or a gain folded along the wrong axis. Also catches kernels
        that do not compile or that spill accumulators, and on Blackwell tensor memory that is
        not freed. A product of 128 rows is read in another way than the 64 of a decode step."""
        block = SwiGLUBlock(DIM, HIDDEN)
        x_type = TensorType(block.dtype, ["B", DIM], device=block.device)
        graph = block.trace(x_type, name="swiglu")
        emitted = graph.emit_mojo(emit_checks=True)

        bits = reference.random_weights(emitted, self.rng)
        # Rows of very different sizes: using another row's norm would show.
        scale = np.array([[0.01], [0.1], [1.0], [3.0]])
        x = to_bf16(scale * self.rng.uniform(-1, 1, (4, DIM)))
        (got,) = run_reference(emitted, self.dir, bits, [{"x": x}], {"B": 4})
        expected = reference.swiglu_block(from_bf16(x), bits, eps=1e-6)
        reference.assert_rows_close(got, expected, 2e-2)

        for target in MOJO_TARGETS:
            with self.subTest(target):
                # On Hopper the service warpgroup needs more than its 40 registers.
                audit_ptx(
                    graph.emit_mojo(target=target, emit_checks=True),
                    self.dir,
                    registers_fit=target is not Target.HOPPER,
                )

    def test_bias(self) -> None:
        """Catches a value per column that is read as one per row or per element, which would also
        read past its end. A symbolic number of rows gives whole Tasks, 64 rows split ones, and
        1 row Tasks with few rows: three templates that find the bias differently."""
        # Not 4 rows: on Blackwell these tiny products then spill one register, which products of
        # the size of GPT-OSS's do not.
        for rows in ("B", 64, 1):
            block = Sequential(
                Linear(DIM, HIDDEN, bias=True), ReLU(), Linear(HIDDEN, DIM, bias=True)
            )
            x_type = TensorType(block.dtype, [rows, DIM], device=block.device)
            graph = block.trace(x_type, name=f"biased_{rows}")
            for target in MOJO_TARGETS:
                with self.subTest(target, rows=rows):
                    # On Hopper the service warpgroup needs more than its 40 registers if the
                    # number of rows is symbolic, with a bias or without.
                    audit_ptx(
                        graph.emit_mojo(target=target, emit_checks=True),
                        self.dir,
                        registers_fit=rows != "B" or target is not Target.HOPPER,
                    )

        # The reference is the same for every number of rows, so one with several is enough.
        graph = block.trace(
            TensorType(block.dtype, [4, DIM], device=block.device), name="biased"
        )
        emitted = graph.emit_mojo(emit_checks=True)
        bits = reference.random_weights(emitted, self.rng)
        x = to_bf16(self.rng.uniform(-1, 1, (4, DIM)))
        (got,) = run_reference(emitted, self.dir, bits, [{"x": x}], {})
        expected = reference.biased_mlp(from_bf16(x), bits)
        reference.assert_rows_close(got, expected, 2e-2)

    def test_mixture_of_experts(self) -> None:
        """Catches rows that read the weights or the bias of another expert, a weighted sum over
        the wrong axis, and a gate or a clamp that is not GPT-OSS's."""
        moe = GptOssMixtureOfExperts(
            DIM, HIDDEN, num_experts=32, experts_per_token=4, clamp=0.5
        )
        block = _ResidualBlock(moe, RMSNorm(DIM, 1e-5))
        # More than one row, because with one every expert's row is that of the token.
        rows = 5
        x_type = TensorType(block.dtype, [rows, DIM], device=block.device)
        graph = block.trace(x_type, name="moe")
        for target in MOJO_TARGETS:
            with self.subTest(target):
                audit_ptx(graph.emit_mojo(target=target, emit_checks=True), self.dir)

        emitted = graph.emit_mojo(emit_checks=True)
        bits = reference.random_weights(emitted, self.rng)
        x = self.rng.uniform(-1, 1, (rows, DIM))
        (got,) = run_reference(emitted, self.dir, bits, [{"x": to_bf16(x)}], {})
        w = {name: from_bf16(value) for name, value in bits.items()}
        h = reference.rms_norm(x, w["norm_weight"], 1e-5)
        parts = {k.removeprefix("mlp_"): v for k, v in w.items()}
        expected = x + reference.mixture_of_experts(
            h, parts, experts_per_token=4, clamp=0.5
        )
        reference.assert_rows_close(got, expected, 3e-2)

    def test_qwen3_logits(self) -> None:
        """Catches bugs in gather, QK-norm, RoPE, the write to the KV cache, grouped-query
        attention, residual wiring, weight folding or the transposed embedding as LM head."""
        self.check_logits(Qwen3ForCausalLM(QWEN3, return_logits=True))

    def test_llama3_logits(self) -> None:
        """Catches attention that still normalizes the heads, or that assumes groups of a
        power of two."""
        self.check_logits(Llama3ForCausalLM(LLAMA3, return_logits=True))

    def test_gpt_oss_logits(self) -> None:
        """Catches a window on the wrong layers or of the wrong length, a missing bias or sink, a
        mixture of experts that a whole model fuses differently than a block, and 4-bit weights
        that are read at the wrong place."""
        config = GPT_OSS
        experts = partial(
            reference.mixture_of_experts,
            experts_per_token=config.num_experts_per_tok,
            clamp=config.swiglu_limit,
        )
        self.check_logits(GptOssForCausalLM(config, return_logits=True), mlp=experts)

    def check_logits(
        self, model: DecoderForCausalLM, *, mlp: reference.Mlp | None = None
    ) -> None:
        config = model.config
        graph = model.trace_decode(max_seq_len=MAX_SEQ_LEN)
        emitted = graph.emit_mojo(emit_checks=True)

        bits = reference.random_weights(emitted, self.rng)
        cos, sin = rope_tables(
            MAX_SEQ_LEN, config.head_dim, config.rope_theta, scaling=config.rope_scaling
        )
        tokens = self.rng.integers(0, config.vocab_size, (1, 4)).astype(np.int32)
        steps = [
            {
                "token_ids": tokens[:, pos],
                "pos": np.array([pos], np.int32),
                "cos": cos,
                "sin": sin,
            }
            for pos in range(tokens.shape[1])
        ]
        got = np.stack(run_reference(emitted, self.dir, bits, steps, {}), axis=1)
        # Over five seeds, bf16 rounding was at most 4.4e-2 off, and leaving out the rotation
        # or swapping its tables at least 0.37 off at some position.
        expected = reference.decoder_logits(config, bits, tokens, mlp)
        reference.assert_rows_close(got, expected, 8e-2)

    def test_qwen3_decode_compiles(self) -> None:
        """Also catches attention that streams the KV cache before TMA can see its mbarriers."""
        graph = Qwen3ForCausalLM(QWEN3).trace_decode(max_seq_len=LONG_MAX_SEQ_LEN)
        blackwell = graph.emit_mojo(target=Target.BLACKWELL)
        self.assertIn("describe_cache[", blackwell.source, "nothing streams the cache")
        self.check_decode_compiles(graph)

    def test_llama3_decode_compiles(self) -> None:
        model = Llama3ForCausalLM(LLAMA3)
        self.check_decode_compiles(model.trace_decode(max_seq_len=MAX_SEQ_LEN))

    def test_gpt_oss_decode_compiles(self) -> None:
        model = GptOssForCausalLM(GPT_OSS)
        self.check_decode_compiles(model.trace_decode(max_seq_len=MAX_SEQ_LEN))

    def test_experts_of_many_rows_compile(self) -> None:
        """Catches a kernel for the rows of an expert that does not compile, or that needs more
        registers than the service warpgroup has. The CPU reference does not run it."""
        graph = GptOssForCausalLM(GPT_OSS).trace_decode(
            batch_size=64, max_seq_len=MAX_SEQ_LEN
        )
        emitted = graph.emit_mojo(target=Target.HOPPER, emit_checks=True)
        self.assertIn("comptime K6_GROUPS_T", emitted.source, "no rows are grouped")
        audit_ptx(emitted, self.dir)

    def check_decode_compiles(self, graph: Graph) -> None:
        """Catches kernels that do not compile or that spill accumulators, and launchers or
        a Python binding that do not compile. Mojo only instantiates the latter for an NVIDIA
        GPU, so they would first fail on the GPU."""
        for target in MOJO_TARGETS:
            with self.subTest(target):
                self.check_compiles(
                    graph.emit_mojo(target=target, emit_checks=True), target
                )

    def check_compiles(self, emitted: EmittedMojo, target: Target) -> None:
        audit_ptx(emitted, self.dir)
        session = InferenceSession(cache_dir=self.dir)
        compiled = session.compile(emitted, target_accelerator=ACCELERATORS[target])
        self.assertTrue(compiled.library.is_file())

    def test_profile_compiles(self) -> None:
        """Catches recording code that does not compile or that makes accumulators spill, and
        any of it in a megakernel that did not ask for it, which would slow that down."""
        graph = Qwen3ForCausalLM(QWEN3).trace_decode(max_seq_len=MAX_SEQ_LEN)
        for target in MOJO_TARGETS:
            with self.subTest(target):
                self.assertNotIn("Recorder", graph.emit_mojo(target=target).source)
                self.check_compiles(
                    graph.emit_mojo(target=target, emit_checks=True, profile=True),
                    target,
                )

    def test_structured_kernels_match_the_reference_on_a_gpu(self) -> None:
        """Catches races between warps and wrong tiling in the attention, argmax and gather
        kernels, which neither the CPU reference nor the PTX audit can see."""
        program = Path(shutil.copy(TESTS_DIR / "structured_kernels.mojo", self.dir))
        if "no GPU" in run_mojo(program):
            self.skipTest("this machine has no GPU")


if __name__ == "__main__":
    unittest.main()
