"""Small graphs that use every kind of kernel, and their comparison with their definition.

``test_megakernels`` runs them on NVIDIA GPUs and ``test_metal`` on Apple GPUs.
"""

from __future__ import annotations

import dataclasses
import unittest
from collections.abc import Callable, Iterator, Mapping
from typing import Protocol

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.dtype import DType
from obelisk.graph import Graph, TensorType
from obelisk.metal.artifact import EmittedMetal
from obelisk.nn import Linear, ReLU, Sequential, SwiGLUBlock
from obelisk.pipelines.architectures.decoder_common import DecoderConfig
from obelisk.pipelines.architectures.dory2 import Dory2Config
from obelisk.pipelines.architectures.gpt_oss import GptOssConfig, GptOssForCausalLM
from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM
from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5Config
from obelisk.tests import reference
from obelisk.tests.reference import from_bf16, to_bf16

type Arrays = Mapping[str, np.ndarray]

DIM, HIDDEN, VOCAB, MAX_SEQ_LEN, BATCH = 256, 512, 256, 64, 4
MANY_ROWS = 64
"""A batch with which an H100 computes the rows of an expert together. For each row, half of the 8
experts are chosen, so an expert also has more rows than are computed at once."""

QWEN3 = Qwen3Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=VOCAB,
)
# A recurrence with groups of 2 heads, and attention with heads of 256 elements.
QWEN3_5 = Qwen3_5Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=256,
    vocab_size=VOCAB,
    layer_types=("linear_attention", "full_attention"),
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    weight_dtype=DType.affine4,
)
# Each kind of layer in and after the loops. Only a third loop reads what the second one did to the
# state.
DORY2 = Dory2Config(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=7,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=VOCAB,
    layer_types=(
        *("linear_attention", "mlp"),
        *("linear_attention", "full_attention", "mlp"),
        *("full_attention", "mlp"),
    ),
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=64,
    linear_value_head_dim=32,
    linear_num_householder=3,
    num_loops=3,
    n_input_layers=2,
    n_recurrent_layers=3,
    n_output_layers=2,
    loop_conditioning_max_loops=4,
    loop_conditioning_hidden_size=32,
    loop_adapter_rank=64,
)
# With so many positions, a B200 streams the cache through SMEM, although it splits each row and KV
# head into 4 parts.
QWEN3_LONG = dataclasses.replace(
    QWEN3, num_attention_heads=8, num_key_value_heads=8, head_dim=128
)
LONG_MAX_SEQ_LEN = 8192
QWEN3_4BIT = dataclasses.replace(
    QWEN3, weight_dtype=DType.affine4, tie_word_embeddings=False
)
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


def trace(name: str) -> Graph:
    """Traces the graph that a test calls ``name``."""
    decoders = {
        "qwen3": lambda: Qwen3ForCausalLM(QWEN3, return_logits=True),
        "llama3": lambda: Llama3ForCausalLM(LLAMA3, return_logits=True),
        "gpt_oss": lambda: GptOssForCausalLM(GPT_OSS, return_logits=True),
        "gpt_oss_many_rows": lambda: GptOssForCausalLM(GPT_OSS, return_logits=True),
        "gpt_oss_long": lambda: GptOssForCausalLM(GPT_OSS_LONG, return_logits=True),
        "qwen3_4bit": lambda: Qwen3ForCausalLM(QWEN3_4BIT, return_logits=True),
        "qwen3_4bit_alone": lambda: Qwen3ForCausalLM(QWEN3_4BIT, return_logits=True),
        "qwen3_long": lambda: Qwen3ForCausalLM(QWEN3_LONG, return_logits=True),
        "qwen3_profile": lambda: Qwen3ForCausalLM(QWEN3, return_logits=True),
    }
    if name in decoders:
        batches = {
            "gpt_oss_many_rows": MANY_ROWS,
            "gpt_oss_long": GPT_OSS_LONG_ROWS,
            "qwen3_4bit_alone": 1,
        }
        return decoders[name]().trace_decode(
            batch_size=batches.get(name, BATCH),
            max_seq_len=LONG_MAX_SEQ_LEN if name.endswith("_long") else MAX_SEQ_LEN,
            name=name,
        )
    block = {
        "mlp": lambda: Sequential(Linear(DIM, HIDDEN), ReLU(), Linear(HIDDEN, DIM)),
        "biased_mlp": lambda: Sequential(
            Linear(DIM, HIDDEN, bias=True), ReLU(), Linear(HIDDEN, DIM, bias=True)
        ),
        "swiglu": lambda: SwiGLUBlock(DIM, HIDDEN),
    }[name]()
    x_type = TensorType(block.dtype, ["B", DIM], device=block.device)
    return block.trace(x_type, name=name)


class Runs(Protocol):
    """A loaded graph."""

    def execute(self, *args: np.ndarray) -> list[np.ndarray]:
        """Runs it once."""


class GraphChecks[Emitted: (EmittedMojo, EmittedMetal)](unittest.TestCase):
    """Runs the graphs. A subclass says how they are emitted and loaded."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)

    def emit(self, name: str) -> Emitted:
        raise NotImplementedError

    def load(
        self,
        emitted: Emitted,
        weights: Arrays,
        dim_sizes: Mapping[str, int],
    ) -> Iterator[tuple[str, Runs]]:
        """Loads a graph in each way in which it can run, and names them."""
        raise NotImplementedError

    def check_block(
        self, name: str, define: Callable[[np.ndarray, Arrays], np.ndarray]
    ) -> None:
        emitted = self.emit(name)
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
        emitted = self.emit(name)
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
        cos, sin = config.rope_tables(max_seq_len)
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
