"""Runs megakernels on an NVIDIA H100, H200 or B200 and compares them with their definition:

    python -m unittest -v obelisk.tests.test_megakernels

Skipped on any other machine. On a machine without the compiler, set ``OBELISK_ARTIFACTS`` to
what ``python -m obelisk.tests.test_megakernels --emit DIR [TARGET]`` wrote on one that has it.

Each graph runs both as a megakernel and as separate kernels. If only the megakernel is
wrong, look at its events; if both are, look at the tiles.
"""

from __future__ import annotations

import dataclasses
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
from obelisk.pipelines.architectures.decoder_common import DecoderConfig
from obelisk.pipelines.architectures.gpt_oss import GptOssConfig, GptOssForCausalLM
from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM
from obelisk.tests import reference
from obelisk.tests.reference import from_bf16, to_bf16

type Arrays = Mapping[str, np.ndarray]

GRAPHS = (
    "mlp",
    "biased_mlp",
    "swiglu",
    "qwen3",
    "llama3",
    "gpt_oss",
    "gpt_oss_many_rows",
    "gpt_oss_long",
    "qwen3_long",
    "qwen3_profile",
)
DIM, HIDDEN, VOCAB, MAX_SEQ_LEN, BATCH = 256, 512, 256, 64, 4
MANY_ROWS = 64
"""A batch with which an H100 computes the rows of an expert together. For each row, half of the 8
experts are chosen, so an expert also has more rows than are computed at once."""


TARGETS = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}
"""The target for each GPU, by a part of its name."""


def target_of_this_machine() -> str | None:
    """The target whose megakernels run on this machine's GPU, if there is one."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    command = [smi, "--query-gpu=name", "--format=csv,noheader"]
    names = subprocess.run(command, capture_output=True, text=True).stdout
    return next((target for gpu, target in TARGETS.items() if gpu in names), None)


QWEN3 = Qwen3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=VOCAB,
)
# With so many positions, a B200 streams the cache through SMEM, although it splits each row and KV
# head into 4 parts.
QWEN3_LONG = dataclasses.replace(
    QWEN3, num_attention_heads=8, num_key_value_heads=8, head_dim=128
)
LONG_MAX_SEQ_LEN = 8192
# Groups of 3 and other head sizes than Qwen3's, as in Llama-3.2-3B.
LLAMA3 = Llama3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=128,
    vocab_size=VOCAB,
    tie_word_embeddings=True,
    rope_scaling=Llama3Config.llama3_2_3b().rope_scaling,
)
# Groups of 8, as in GPT-OSS 20B, and one layer of each kind. The window is shorter than the
# sequence that the test decodes, and fewer experts than there are rows times 4 make rows share.
# The hidden projections get tiles of 48 columns, whose pages of 17 rows of 4-bit weights are no
# multiple of the 128 bytes that TMA aligns to.
GPT_OSS = GptOssConfig(
    hidden_size=DIM,
    intermediate_size=3 * DIM // 2,
    num_hidden_layers=2,
    num_attention_heads=16,
    num_key_value_heads=2,
    vocab_size=VOCAB,
    layer_types=("sliding_attention", "full_attention"),
    sliding_window=20,
    num_local_experts=8,
)
# With 8 KV heads and 16 rows, an H100 has a Task for each SM without splitting any. So a Task has
# more tokens than its ring holds, and tensor cores attend to them.
GPT_OSS_LONG = dataclasses.replace(
    GPT_OSS, num_attention_heads=64, num_key_value_heads=8
)
GPT_OSS_LONG_ROWS = 16


def emit(name: str, target: str | None = None) -> EmittedMojo:
    """Compiles one of ``GRAPHS``, or loads it if ``OBELISK_ARTIFACTS`` is set.

    Args:
        name: The graph.
        target: The value of a ``Target``. Defaults to the one of this machine, or Hopper.
    """
    if artifacts := os.environ.get("OBELISK_ARTIFACTS"):
        return EmittedMojo.load(Path(artifacts) / name)
    # The compiler, which machines that only load artifacts do not have.
    from obelisk.compiler import Target

    chosen = Target(target or target_of_this_machine() or Target.HOPPER)
    decoders = {
        "qwen3": lambda: Qwen3ForCausalLM(QWEN3, return_logits=True),
        "llama3": lambda: Llama3ForCausalLM(LLAMA3, return_logits=True),
        "gpt_oss": lambda: GptOssForCausalLM(GPT_OSS, return_logits=True),
        "gpt_oss_many_rows": lambda: GptOssForCausalLM(GPT_OSS, return_logits=True),
        "gpt_oss_long": lambda: GptOssForCausalLM(GPT_OSS_LONG, return_logits=True),
        "qwen3_long": lambda: Qwen3ForCausalLM(QWEN3_LONG, return_logits=True),
        "qwen3_profile": lambda: Qwen3ForCausalLM(QWEN3, return_logits=True),
    }
    if name in decoders:
        model = decoders[name]()
        batch, max_seq_len = BATCH, MAX_SEQ_LEN
        if name in ("qwen3_long", "gpt_oss_long"):
            max_seq_len = LONG_MAX_SEQ_LEN
        if name == "gpt_oss_many_rows":
            batch = MANY_ROWS
        if name == "gpt_oss_long":
            batch = GPT_OSS_LONG_ROWS
        graph = model.trace_decode(batch_size=batch, max_seq_len=max_seq_len, name=name)
        return graph.emit_mojo(target=chosen, profile=name == "qwen3_profile")
    block = {
        "mlp": lambda: Sequential(Linear(DIM, HIDDEN), ReLU(), Linear(HIDDEN, DIM)),
        "biased_mlp": lambda: Sequential(
            Linear(DIM, HIDDEN, bias=True), ReLU(), Linear(HIDDEN, DIM, bias=True)
        ),
        "swiglu": lambda: SwiGLUBlock(DIM, HIDDEN),
    }[name]()
    x_type = TensorType(block.dtype, ["B", DIM], device=block.device)
    return block.trace(x_type, name=name).emit_mojo(target=chosen)


@unittest.skipUnless(target_of_this_machine(), "needs an NVIDIA H100, H200 or B200")
class MegakernelTests(unittest.TestCase):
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
            # The PTX audit cannot see this: the driver allocates registers after it. Separate
            # kernels are left out, because products with a bias and 4 rows of these small sizes
            # spill 8 bytes on Blackwell. Those of real models do not (`docs/Improvements.md`).
            if not separate:
                for kernel in model.kernels():
                    with self.subTest(kernel=kernel):
                        self.assertEqual(kernel.spilled_bytes, 0)
            yield mode, model

    def check_block(
        self, name: str, define: Callable[[np.ndarray, Arrays], np.ndarray]
    ) -> None:
        emitted = emit(name)
        bits = reference.random_weights(emitted, self.rng)
        # 10000 rows leave a partial tile, and make more Tasks than any of these GPUs has SMs, so
        # that the roles of an SM go from one Task to the next.
        for rows in (1024, 10_000):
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

    def test_bias(self) -> None:
        """Adds a side input with a value per column, which only the GPU loads through TMA."""
        self.check_block("biased_mlp", reference.biased_mlp)

    def test_swiglu(self) -> None:
        """Adds two products that share A, a row sum, a side input and derived weights."""

        def define(x: np.ndarray, w: Arrays) -> np.ndarray:
            return reference.swiglu_block(x, w, eps=1e-6)

        self.check_block("swiglu", define)

    def check_decode(
        self,
        name: str,
        config: DecoderConfig,
        *,
        mlp: reference.Mlp | None = None,
        margins: list[np.ndarray] | None = None,
        batch: int = BATCH,
        length: int = 40,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        """Decodes token by token, against the whole sequence computed at once. That catches
        a wrong KV cache write one step later.

        ``mlp`` may append to ``margins``, for every token, how far it was from another choice.
        Tokens for which rounding can change the choice are not compared.
        """
        emitted = emit(name)
        bits = reference.random_weights(emitted, self.rng)
        tokens = self.rng.integers(0, VOCAB, (batch, length)).astype(np.int32)
        expected = reference.decoder_logits(config, bits, tokens, mlp)
        is_decided = np.full(tokens.shape, True)
        if margins:
            # On an H100, rounding changed the choice for 15 of 960 tokens, whose margins were at
            # most 0.0136. With the other choice, the reference was as close as for other tokens.
            is_decided = np.min(margins, axis=0).reshape(tokens.shape) > 0.03
        # Another choice stays in the KV cache, so the later tokens of its row are further off. With
        # 64 rows on an H100, a tie in a first token put two later ones 0.135 and 0.121 off, whether
        # rows were computed together or each by itself.
        was_decided = np.logical_and.accumulate(is_decided, axis=1)
        cos, sin = rope_tables(
            max_seq_len, config.head_dim, config.rope_theta, scaling=config.rope_scaling
        )
        fixed = {**bits, "cos": cos, "sin": sin}
        for mode, model in self.load(emitted, fixed, {}):
            for pos in range(tokens.shape[1]):
                with self.subTest(mode=mode, pos=pos):
                    (logits,) = model.execute(
                        tokens[:, pos], np.full(batch, pos, np.int32)
                    )
                    # On the CPU, correct bf16 rounding is up to 6.4e-2 off for this model.
                    tol = np.where(was_decided[:, pos], 0.12, 0.2)[:, None]
                    rows = is_decided[:, pos]
                    reference.assert_rows_close(
                        from_bf16(logits)[rows], expected[rows, pos], tol[rows]
                    )

    def test_qwen3_decode(self) -> None:
        """Adds gather, attention with normalized heads, and KV caches."""
        self.check_decode("qwen3", QWEN3)

    def test_long_decode(self) -> None:
        """Streams the KV cache on a B200, and goes through its pages more than once."""
        self.check_decode(
            "qwen3_long",
            QWEN3_LONG,
            length=600,
            max_seq_len=LONG_MAX_SEQ_LEN,
        )

    def test_llama3_decode(self) -> None:
        """Attention without normalized heads, which is another kernel, in groups of 3."""
        self.check_decode("llama3", LLAMA3)

    def test_gpt_oss_decode(self) -> None:
        """Adds a window, sinks and biases to attention, and experts, whose weights are loaded from
        an address that another Task computed."""
        self.check_gpt_oss("gpt_oss", GPT_OSS, BATCH)

    def test_gpt_oss_decode_of_many_rows(self) -> None:
        """Computes the rows of an expert together, on an H100."""
        self.check_gpt_oss("gpt_oss_many_rows", GPT_OSS, MANY_ROWS)

    def test_long_gpt_oss_decode(self) -> None:
        """Attends to the KV cache on tensor cores of an H100, and goes round the ring of pages."""
        self.check_gpt_oss(
            "gpt_oss_long",
            GPT_OSS_LONG,
            GPT_OSS_LONG_ROWS,
            length=600,
            max_seq_len=LONG_MAX_SEQ_LEN,
        )

    def check_gpt_oss(
        self,
        name: str,
        config: GptOssConfig,
        batch: int,
        *,
        length: int = 40,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        experts_per_token = config.num_experts_per_tok
        margins: list[np.ndarray] = []

        def experts(x: np.ndarray, w: Arrays) -> np.ndarray:
            margins.append(
                reference.expert_margins(x, w, experts_per_token=experts_per_token)
            )
            return reference.mixture_of_experts(
                x, w, experts_per_token=experts_per_token, clamp=config.swiglu_limit
            )

        self.check_decode(
            name,
            config,
            mlp=experts,
            margins=margins,
            batch=batch,
            length=length,
            max_seq_len=max_seq_len,
        )

    def test_profile(self) -> None:
        """Catches recording that changes the result, a role that writes to the record of
        another task, records that are not cleared between runs, and clocks of the SMs that
        are not aligned."""
        plain, profiled = emit("qwen3"), emit("qwen3_profile")
        cos, sin = rope_tables(MAX_SEQ_LEN, QWEN3.head_dim, QWEN3.rope_theta)
        fixed = {
            **reference.random_weights(plain, self.rng),
            "cos": cos,
            "sin": sin,
        }
        args = (np.arange(BATCH, dtype=np.int32), np.zeros(BATCH, np.int32))
        models = [
            self.session.init(self.session.compile(emitted), weights_registry=fixed)
            for emitted in (plain, profiled)
        ]
        (expected,), (logits,) = (model.execute(*args) for model in models)
        np.testing.assert_array_equal(logits, expected)
        models[1].execute(*args)
        timeline = models[1].timeline()

        print(timeline.summary())
        for phase in np.unique(timeline.family * 2 + timeline.is_merge):
            mine = timeline.family * 2 + timeline.is_merge == phase
            tasks = np.sort(timeline.task[mine])
            np.testing.assert_array_equal(tasks, np.arange(len(tasks)))
        self.assertEqual(set(timeline.family), set(range(profiled.num_task_families)))
        for activity, time in timeline.activities().items():
            with self.subTest(activity):
                self.assertGreaterEqual(time.min(), -1.0)
        # Not tuned: one step of the coarsest shared timer that is reported for an H100. The
        # summary printed above has the measured value.
        self.assertLess(timeline.clock_error(), 1000)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--emit"]:
        for graph in GRAPHS:
            emit(graph, *sys.argv[3:4]).save(Path(sys.argv[2]) / graph)
    else:
        unittest.main()
