"""Tests of the Qwen3, Llama 3 and GPT-OSS models and of converting their checkpoints:

    pixi run python -m unittest obelisk.tests.test_architectures

`test_emitted_mojo.py` and `test_megakernels.py` check what the model computes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import unittest
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

from obelisk import mxfp4
from obelisk.artifact import BufferRole
from obelisk.compiler import parse_ir
from obelisk.dtype import DType
from obelisk.errors import CompileError, VerificationError
from obelisk.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from obelisk.nn import rope_tables
from obelisk.pipelines.architectures.decoder_common import DecoderConfig
from obelisk.pipelines.architectures.decoder_common.weight_adapters import (
    convert_state_dict,
)
from obelisk.pipelines.architectures.gpt_oss import GptOssConfig, GptOssForCausalLM
from obelisk.pipelines.architectures.gpt_oss import weight_adapters as gpt_oss
from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM
from obelisk.tests import reference

TINY = Qwen3Config(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=256,
)
TINY_LLAMA = Llama3Config(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=256,
    tie_word_embeddings=False,
)
TINY_GPT_OSS = GptOssConfig(
    hidden_size=256,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=16,
    num_key_value_heads=2,
    vocab_size=256,
    layer_types=("sliding_attention", "full_attention"),
    num_local_experts=8,
)
MODELS = (
    Qwen3ForCausalLM(TINY),
    Llama3ForCausalLM(TINY_LLAMA),
    GptOssForCausalLM(TINY_GPT_OSS),
)


def convert(
    checkpoint: Mapping[str, np.ndarray], config: DecoderConfig
) -> Mapping[str, np.ndarray]:
    if isinstance(config, GptOssConfig):
        return gpt_oss.convert_state_dict(checkpoint, config, max_seq_len=64)
    return convert_state_dict(checkpoint, config, max_seq_len=64)


class FakeCheckpoint(Mapping[str, np.ndarray]):
    """Random arrays with the names and shapes of a HuggingFace checkpoint, which records
    what is read."""

    def __init__(self, config: DecoderConfig) -> None:
        dim, hidden = config.hidden_size, config.intermediate_size
        heads = config.num_attention_heads * config.head_dim
        shapes: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (config.vocab_size, dim),
            "model.norm.weight": (dim,),
        }
        if not config.tie_word_embeddings:
            shapes["lm_head.weight"] = (config.vocab_size, dim)
        for i in range(config.num_hidden_layers):
            layer = {
                "input_layernorm": (dim,),
                "post_attention_layernorm": (dim,),
                "self_attn.q_proj": (heads, dim),
                "self_attn.k_proj": (config.kv_dim, dim),
                "self_attn.v_proj": (config.kv_dim, dim),
                "self_attn.o_proj": (dim, heads),
            }
            if config.qk_norm:
                layer["self_attn.q_norm"] = layer["self_attn.k_norm"] = (
                    config.head_dim,
                )
            if isinstance(config, GptOssConfig):
                experts = config.num_local_experts
                layer["mlp.router"] = (experts, dim)
                for part, outputs, inputs in (
                    ("gate_up_proj", 2 * hidden, dim),
                    ("down_proj", dim, hidden),
                ):
                    name = f"model.layers.{i}.mlp.experts.{part}"
                    shapes[f"{name}_blocks"] = (experts, outputs, inputs // 32, 16)
                    shapes[f"{name}_scales"] = (experts, outputs, inputs // 32)
                    shapes[f"{name}_bias"] = (experts, outputs)
            else:
                layer["mlp.gate_proj"] = layer["mlp.up_proj"] = (hidden, dim)
                layer["mlp.down_proj"] = (dim, hidden)
            for module, shape in layer.items():
                name = f"model.layers.{i}.{module}"
                shapes[f"{name}.weight"] = shape
                if config.attention_bias and "norm" not in module:
                    shapes[f"{name}.bias"] = shape[:1]
            if config.attention_sinks:
                sinks = (config.num_attention_heads,)
                shapes[f"model.layers.{i}.self_attn.sinks"] = sinks
        rng = np.random.default_rng(0)
        self.arrays = {
            name: rng.integers(0, 1 << 8, shape, np.uint8)
            if name.endswith("_blocks")
            else rng.integers(100, 140, shape, np.uint8)
            if name.endswith("_scales")
            else rng.integers(0, 1 << 16, shape, np.uint16)
            for name, shape in shapes.items()
        }
        self.read: list[str] = []

    def __getitem__(self, name: str) -> np.ndarray:
        self.read.append(name)
        return self.arrays[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.arrays)

    def __len__(self) -> int:
        return len(self.arrays)


def stored_shape(type: TensorType) -> list[int]:
    """The shape of the array that the engine takes for a tensor of ``type``."""
    shape = [int(d) for d in type.shape]
    if type.dtype is DType.mxfp4:
        # 128 rows of 4-bit elements take 17 of 32-bit words.
        shape[-2] = math.ceil(shape[-2] / 128) * 17
    return shape


class CheckpointTests(unittest.TestCase):
    def test_converts_to_exactly_the_inputs_of_the_graph(self) -> None:
        """Catches a module that is renamed or added in the model but not in the conversion, a
        tensor of the checkpoint that is dropped, and a missing transposition. The weights that
        are square would load without an error and give wrong tokens."""
        for model in MODELS:
            config = model.config
            with self.subTest(config=config):
                checkpoint = FakeCheckpoint(config)
                converted = convert(checkpoint, config)
                self.assertEqual(checkpoint.read, [], "conversion must be lazy")

                graph = model.trace_decode(max_seq_len=64)
                types = {name: value.type for name, value in graph.parameters.items()}
                types |= {"cos": graph.inputs[2].type, "sin": graph.inputs[3].type}
                arrays = dict(converted)
                self.assertEqual(
                    {name: list(array.shape) for name, array in arrays.items()},
                    {name: stored_shape(type) for name, type in types.items()},
                )
                self.assertEqual(set(checkpoint.read), set(checkpoint.arrays))

                layer = "model.layers.1.self_attn"
                q, k, v, o = (
                    checkpoint.arrays[f"{layer}.{p}_proj.weight"].T for p in "qkvo"
                )
                np.testing.assert_array_equal(
                    arrays["layers_1_self_attn_qkv_proj_weight"], np.hstack([q, k, v])
                )
                np.testing.assert_array_equal(
                    arrays["layers_1_self_attn_o_proj_weight"], o
                )

    def test_reads_the_experts_of_gpt_oss(self) -> None:
        """Catches the two codes of a byte in the wrong order, a scale that is off by one, and
        gate and up projections that are not taken apart, which have the same shape."""
        checkpoint = FakeCheckpoint(TINY_GPT_OSS)
        experts = "model.layers.1.mlp.experts.gate_up_proj"
        arrays = convert(checkpoint, TINY_GPT_OSS)
        gate = reference.from_mxfp4(arrays["layers_1_mlp_gate_proj_weight"])
        up = reference.from_mxfp4(arrays["layers_1_mlp_up_proj_weight"])

        def value(e: int, i: int, o: int) -> float:
            """One element of the checkpoint by the definition of MXFP4."""
            block, element = divmod(i, 32)
            byte = int(
                checkpoint.arrays[f"{experts}_blocks"][e, o, block, element // 2]
            )
            code = byte >> 4 if element % 2 else byte & 15
            scale = int(checkpoint.arrays[f"{experts}_scales"][e, o, block]) - 127
            sign, exponent, mantissa = code >> 3, code >> 1 & 3, code & 1
            magnitude = (
                (1 + mantissa / 2) * 2.0 ** (exponent - 1) if exponent else mantissa / 2
            )
            return (-1) ** sign * magnitude * 2.0**scale

        # An input in the first block and in the last, at an even and an odd position.
        for e, i, o in ((0, 0, 0), (3, 5, 1), (7, 255, 127), (7, 254, 60)):
            with self.subTest(expert=e, input=i, output=o):
                self.assertEqual(gate[e, i, o], value(e, i, 2 * o))
                self.assertEqual(up[e, i, o], value(e, i, 2 * o + 1))

    def test_rejects_scales_that_kernels_cannot_decode(self) -> None:
        """Catches an exponent that wraps around in the kernel, which gives wrong numbers."""
        blocks = np.zeros([1, 4, 16], np.uint8)
        mxfp4.pack(blocks, np.full([1, 4], 228, np.uint8))
        with self.assertRaisesRegex(ValueError, "scale byte is 229"):
            mxfp4.pack(blocks, np.full([1, 4], 229, np.uint8))

    def test_rejects_a_checkpoint_with_other_hyperparameters(self) -> None:
        """Catches a wrong `rope_theta` that is ignored because transformers 5 nests it: no
        shape depends on it, so only the output would be wrong."""
        theirs = dataclasses.asdict(TINY)
        TINY.check_checkpoint(theirs)
        del theirs["rope_theta"]
        TINY.check_checkpoint(theirs | {"rope_parameters": {"rope_theta": 1e6}})
        for wrong in ({}, {"rope_parameters": {"rope_theta": 1e4}}):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "rope_theta"):
                TINY.check_checkpoint(theirs | wrong)

    def test_reads_the_rope_scaling_of_a_checkpoint(self) -> None:
        """Catches a scaling that is ignored, for either layout of `config.json`, and one that
        is lost on the way to the GPU machine. No shape depends on it."""
        ours = Llama3Config.llama3_2_1b()
        theirs = dataclasses.asdict(ours)
        self.assertEqual(Llama3Config.from_dict(theirs), ours)

        scaling = theirs.pop("rope_scaling") | {"rope_type": "llama3"}
        ours.check_checkpoint(theirs | {"rope_scaling": scaling})
        nested = {"rope_theta": theirs["rope_theta"], **scaling}
        ours.check_checkpoint(theirs | {"rope_parameters": nested})
        for wrong in (None, scaling | {"factor": 8.0}, scaling | {"rope_type": "yarn"}):
            with (
                self.subTest(wrong),
                self.assertRaisesRegex(ValueError, "rope_scaling"),
            ):
                ours.check_checkpoint(theirs | {"rope_scaling": wrong})

    def test_reads_the_config_of_gpt_oss(self) -> None:
        """Catches a field that `config.json` spells differently, layer types that become a list on
        the way to the GPU machine, and YaRN that rounds its positions, which we do not compute."""
        ours = GptOssConfig.gpt_oss_20b()
        theirs = json.loads(json.dumps(dataclasses.asdict(ours)))
        self.assertEqual(GptOssConfig.from_dict(theirs), ours)

        scaling = theirs["rope_scaling"] | {"rope_type": "yarn", "truncate": False}
        ours.check_checkpoint(theirs | {"rope_scaling": scaling})
        del scaling["truncate"]
        for name, wrong in (
            ("rope_scaling", scaling),
            ("layer_types", ["full_attention"] * 24),
            ("num_experts_per_tok", 2),
        ):
            theirs_changed = theirs | {"rope_scaling": scaling | {"truncate": False}}
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                ours.check_checkpoint(theirs_changed | {name: wrong})

    def test_scaled_rope_tables_match_the_definition(self) -> None:
        """Catches a scaling that slows down the wrong pairs, or tables without the magnitude of
        YaRN. Every pair of a real model is checked, and they reach all cases of the definitions."""
        for config, magnitude in (
            (Llama3Config.llama3_2_1b(), 1.0),
            (GptOssConfig.gpt_oss_20b(), 0.1 * math.log(32) + 1),
        ):
            tables = rope_tables(
                4096, config.head_dim, config.rope_theta, scaling=config.rope_scaling
            )
            angles = np.outer(np.arange(4096), reference.rope_frequencies(config))
            for table, function in zip(tables, (np.cos, np.sin), strict=True):
                with self.subTest(config.architecture):
                    np.testing.assert_allclose(
                        table, function(angles) * magnitude, rtol=0, atol=1e-7
                    )

    def test_rope_tables_are_the_rounded_definition(self) -> None:
        """Catches angles computed in float32, which are visibly off at late positions, and a
        change of any bit that kernels were validated with."""
        config = Qwen3Config.qwen3_1_7b()
        frequencies = [
            1 / config.rope_theta ** (2 * i / config.head_dim)
            for i in range(config.head_dim // 2)
        ]
        tables = rope_tables(4096, config.head_dim, config.rope_theta)
        for table, function in zip(tables, (math.cos, math.sin), strict=True):
            exact = [[function(pos * f) for f in frequencies] for pos in range(4096)]
            np.testing.assert_array_equal(table, np.array(exact, np.float32))
            self.assertEqual(table.dtype, np.float32)


_GPU = DeviceRef.GPU()
_CACHE = TensorType(DType.bfloat16, [16, 128], _GPU)
_TABLE = TensorType(DType.float32, [16, 32], _GPU)
_POS = TensorType(DType.int32, [1], _GPU)
_GAIN = TensorType(DType.bfloat16, [64], _GPU)
ATTENTION_INPUTS = [
    TensorType(DType.bfloat16, [1, 512], _GPU),
    *[_CACHE] * 2,
    *[_TABLE] * 2,
    *[_POS] * 2,
    *[_GAIN] * 2,
]

type Norm = Callable[[TensorValue, TensorValue], TensorValue]


def norm_to_f32(x: TensorValue, gain: TensorValue) -> TensorValue:
    return ops.rms_norm(x, gain, 1e-6, out_dtype=DType.float32)


def attend(
    qkv: TensorValue,
    k_cache: TensorValue,
    v_cache: TensorValue,
    cos: TensorValue,
    sin: TensorValue,
    pos: TensorValue,
    pos2: TensorValue,
    q_gain: TensorValue,
    k_gain: TensorValue,
    *,
    q_norm: Norm | None = norm_to_f32,
    k_norm: Norm | None = norm_to_f32,
    order: str = "qkv",
    swap_tables: bool = False,
    other_pos: bool = False,
    read_again: bool = False,
    rotate: bool = True,
) -> TensorValue:
    """Attention with 4 query heads and 2 KV heads of 64 elements. Its inputs have the types
    ``ATTENTION_INPUTS``, and each option changes one step."""
    sizes = {"q": 256, "k": 128, "v": 128}
    parts = dict(
        zip(order, ops.split(qkv, [sizes[part] for part in order]), strict=True)
    )
    q = ops.reshape(parts["q"], [1, 4, 64])
    k = ops.reshape(parts["k"], [1, 2, 64])
    q = q if q_norm is None else q_norm(q, q_gain)
    k = k if k_norm is None else k_norm(k, k_gain)
    k_tables = (sin, cos) if swap_tables else (cos, sin)
    if rotate:
        q = ops.rope(q, cos, sin, pos, out_dtype=qkv.dtype)
        k = ops.rope(k, *k_tables, pos, out_dtype=qkv.dtype)
    else:
        q, k = ops.cast(q, qkv.dtype), ops.cast(k, qkv.dtype)
    k_all = ops.cache_append(k_cache, ops.reshape(k, [1, 128]), pos)
    v_all = ops.cache_append(v_cache, parts["v"], pos2 if other_pos else pos)
    y = ops.attention(q, k_all, v_all, pos)
    return y + ops.attention(q, k_all, v_all, pos) if read_again else y


class GraphTests(unittest.TestCase):
    def test_compiles_with_and_without_tied_embeddings_and_qk_norm(self) -> None:
        """Catches layers that no longer fuse, norms that are not folded into the weights, and
        KV caches that the caller would have to pass."""
        for model in MODELS:
            config = model.config
            graph = model.trace_decode(max_seq_len=64)
            emitted = graph.emit_mojo(emit_baseline=False)
            # The embedding, the LM head and argmax. Per layer: QKV, attention, O, gate with
            # up, and down. With experts also the router, its choice, and the sum over them.
            per_layer = 8 if isinstance(config, GptOssConfig) else 5
            self.assertEqual(
                emitted.num_task_families, 3 + per_layer * config.num_hidden_layers
            )
            self.assertGreater(len(emitted.init_buffers), 0)
            state = [b.name for b in emitted.buffers if b.role is BufferRole.STATE]
            self.assertEqual(state, [f"kv_caches_{i}" for i in range(4)])

    def test_code_does_not_grow_with_depth(self) -> None:
        """Catches anything specific to one layer, such as a name, that leaks into the code of
        a task family. Layers would then stop sharing code, and the kernel would outgrow the
        instruction cache."""

        def num_functions(num_layers: int) -> int:
            config = dataclasses.replace(TINY, num_hidden_layers=num_layers)
            graph = Qwen3ForCausalLM(config).trace_decode(max_seq_len=64)
            source = graph.emit_mojo(emit_baseline=False).source
            return source.count("_tasks[with_events: Bool]")

        self.assertEqual(num_functions(4), num_functions(7))

    def test_rejects_a_head_size_the_kernel_cannot_split(self) -> None:
        """Catches the attention kernel being emitted for a head size it would get wrong."""
        config = dataclasses.replace(TINY, head_dim=96)
        graph = Qwen3ForCausalLM(config).trace_decode(max_seq_len=64)
        with self.assertRaisesRegex(CompileError, "head_dim 96"):
            graph.emit_mojo()

    def test_attention_must_own_its_caches(self) -> None:
        """Catches a KV cache that something else reads or writes. Attention updates it in
        place, so the result would depend on which of them runs first."""
        for case, reason in (
            ("shared by two layers", "it has 2 uses"),
            ("computed", "must be an input of the graph"),
        ):
            with (
                self.subTest(case),
                self.assertRaisesRegex(VerificationError, reason),
                Graph("attn", input_types=ATTENTION_INPUTS) as graph,
            ):
                qkv, k, v, *rest = graph.inputs
                if case == "computed":
                    graph.output(attend(qkv, ops.relu(k), v, *rest))
                else:
                    graph.output(attend(qkv, k, v, *rest) + attend(qkv, k, v, *rest))

    def test_steps_that_the_attention_kernel_lacks_are_rejected(self) -> None:
        """Catches fusion that drops or changes a step before attention. The kernel would run
        and give wrong tokens. Each case differs from a legal graph in one step."""
        with Graph("attn", input_types=ATTENTION_INPUTS) as graph:
            graph.output(attend(*graph.inputs))
        graph.compile()

        def rounded_norm(x: TensorValue, gain: TensorValue) -> TensorValue:
            return ops.rms_norm(x, gain, 1e-6)

        def other_eps(x: TensorValue, gain: TensorValue) -> TensorValue:
            return ops.rms_norm(x, gain, 1e-5, out_dtype=DType.float32)

        def not_a_mean(x: TensorValue, gain: TensorValue) -> TensorValue:
            wide = ops.cast(x, DType.float32)
            inv = ops.rsqrt(ops.sum(wide * wide) * 0.5 + 1e-6)
            unit = wide * ops.broadcast_to(inv, x.shape, dims=[0, 1])
            unit = ops.cast(ops.cast(unit, x.dtype), DType.float32)
            return unit * ops.cast(gain, DType.float32)

        cases: list[tuple[str, dict[str, Any], str]] = [
            ("rounded", {"q_norm": rounded_norm, "k_norm": rounded_norm}, "rounded"),
            ("not a mean", {"q_norm": not_a_mean, "k_norm": not_a_mean}, "RMSNorm"),
            ("epsilons differ", {"k_norm": other_eps}, "normalized alike"),
            ("keys are not normalized", {"k_norm": None}, "normalized alike"),
            ("keys come first", {"order": "kqv"}, "in this order"),
            ("angles swapped for keys", {"swap_tables": True}, "same angles"),
            ("cache written elsewhere", {"other_pos": True}, "same positions"),
            ("cache read again", {"read_again": True}, "nothing else may use"),
            ("not rotated", {"rotate": False}, "must be rotated"),
        ]
        for case, change, reason in cases:
            with (
                self.subTest(case),
                Graph("attn", input_types=ATTENTION_INPUTS) as graph,
            ):
                graph.output(attend(*graph.inputs, **change))
                with self.assertRaisesRegex(CompileError, reason):
                    graph.compile()

    def test_races_on_what_attention_and_argmax_access_are_rejected(self) -> None:
        """Catches the race verifier ignoring what attention and argmax tasks access."""
        text = (
            Qwen3ForCausalLM(TINY).trace_decode(max_seq_len=64).compile("mkt_a").to_ir()
        )
        parse_ir(text).verify()
        attention = [t for t in _tasks(text) if "mkt.decode_attn" in t]
        argmax = next(t for t in _tasks(text) if "mkt.argmax_rows" in t)
        lm_head = _tasks(text)[-2]

        # Both layers update the cache of the first.
        first, second = (_operands(t) for t in attention)
        shared = attention[1].replace(second[2], first[2], 1)

        # The LM head signals once per tile of logits, but argmax waits for the first alone.
        event = _operands(argmax)[1]
        signal = re.search(r"mkt.event_signal \((v\d+), (v\d+)\)", lm_head)
        coords = re.search(r"\((v\d+): mkt.coord , (v\d+): mkt.coord", lm_head)
        waited = re.search(r"mkt.event_wait \((v\d+),", argmax)
        declared = re.search(rf"{event} = mkt.events .*;", text)
        grid = re.search(r"<grid = \[1, (\d+)\]>", lm_head)
        assert signal and coords and waited and declared and grid
        n_tiles = grid[1]
        per_tile = {
            declared[0]: f"{event} = mkt.events <trigger = [uniform(1), uniform(1)]>"
            f" : mkt.events <[1, {n_tiles}]>;",
            f"{signal[1]}: mkt.events <[1, 1]>": f"{signal[1]}: mkt.events <[1, {n_tiles}]>",
            f"{waited[1]}: mkt.events <[1, 1]>": f"{waited[1]}: mkt.events <[1, {n_tiles}]>",
            f"{signal[0]} <coord = [c0 / 1, 0]>": "mkt.event_signal "
            f"({signal[1]}, {coords[1]}, {coords[2]}) <coord = [c0 / 1, c1 / 1]>",
        }
        partial = text
        for old, new in per_tile.items():
            self.assertEqual(partial.count(old), 1, old)
            partial = partial.replace(old, new)

        for mutated, reason in (
            (text.replace(attention[1], shared), "no other op touches"),
            (partial, "no earlier mkt.event_wait guarantees"),
        ):
            with (
                self.subTest(reason),
                self.assertRaisesRegex(VerificationError, reason),
            ):
                parse_ir(mutated).verify()


def _tasks(text: str) -> list[str]:
    """The text of each task family of a task graph."""
    return re.findall(r"^    mkt\.tasks .*?^    \}", text, re.MULTILINE | re.DOTALL)


def _operands(task: str) -> list[str]:
    """The buffers and events passed to a task family."""
    found = re.search(r"\(([^)]*)\)", task)
    assert found
    return found[1].split(", ")


if __name__ == "__main__":
    unittest.main()
