"""Tests of the Python front end against the real compiler.

pixi run python -m unittest obelisk.tests.test_frontend
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
import tempfile
import textwrap
import unittest
from pathlib import Path

import obelisk
from obelisk.artifact import runtime_digest
from obelisk.compiler import BufferRole, EmittedMojo, Rewrites, Stage, parse_ir
from obelisk.dtype import DType
from obelisk.errors import CompileError, GraphBuildError, VerificationError
from obelisk.graph import DeviceRef, Graph, TensorType, ops
from obelisk.nn import (
    Linear,
    Module,
    ModuleList,
    Qwen3Config,
    Qwen3ForCausalLM,
    ReLU,
    Sequential,
    SwiGLUBlock,
)
from obelisk.tensor import Tensor, default_dtype

GPU = DeviceRef.GPU()


def relu_mlp() -> tuple[Module[[Tensor], Tensor], TensorType]:
    """Returns the two-layer MLP that Hopper codegen is tuned for, and its input type."""
    with default_dtype(DType.float16):
        mlp = Sequential(Linear(4096, 4096), ReLU(), Linear(4096, 4096))
    return mlp, TensorType(DType.float16, ["B", 4096], mlp.device)


class GraphTests(unittest.TestCase):
    def test_round_trips_and_compiles_to_every_stage(self) -> None:
        """Catches a stage number that does not match the compiler's, IR that does not
        parse back, and compilation that changes the source graph."""
        x_type = TensorType(DType.float16, ["B", 4096], GPU)
        w_type = TensorType(DType.float16, [4096, 4096], GPU)
        with Graph("mlp", {"x": x_type, "w1": w_type, "w2": w_type}) as graph:
            x, w1, w2 = graph.inputs
            h = x @ w1
            self.assertEqual(h.type, x_type)
            graph.output(ops.relu(h) @ w2)

        source_ir = graph.to_ir()
        parse_ir(source_ir).verify()

        for stage in Stage:
            graph.compile(stage).verify()
        self.assertEqual(graph.to_ir(), source_ir)
        self.assertIn("mkf.kernel", graph.compile("fused").to_ir())
        self.assertIn("mkt.role", graph.compile("mkt").to_ir())

    def test_rejects_values_of_no_graph_or_another_graph(self) -> None:
        """Handles are plain integers, so using one in the wrong graph would silently
        pick an unrelated value."""
        x_type = TensorType(DType.float16, [4, 4], GPU)
        with Graph("first", [x_type]) as first:
            first.output(first.inputs[0])

        with self.assertRaisesRegex(GraphBuildError, "no graph is active"):
            ops.relu(first.inputs[0])
        with Graph("second", [x_type]) as second:
            with self.assertRaisesRegex(GraphBuildError, "belongs to graph `first`"):
                ops.relu(first.inputs[0])
            second.output(second.inputs[0])

    def test_missing_output_raises_and_deactivates_the_graph(self) -> None:
        """Catches an incomplete graph that is accepted, or that stays active after the
        error and collects the operations of the next one."""
        with self.assertRaises(VerificationError):
            with Graph("incomplete", [TensorType(DType.float16, [4, 4], GPU)]):
                pass
        with self.assertRaises(GraphBuildError):
            _ = Graph.current

    def test_reports_type_errors_where_the_op_is_built(self) -> None:
        """Catches compiler errors that are swallowed or lose their message."""
        a_type = TensorType(DType.float16, [4, 8], GPU)
        narrow = TensorType(DType.float16, [16, 4], GPU)
        elsewhere = TensorType(DType.float16, [8, 4], DeviceRef.GPU(1))
        with Graph("bad", [a_type, narrow, elsewhere]) as graph:
            a, b, c = graph.inputs
            with self.assertRaisesRegex(
                GraphBuildError, "contracted dimensions differ"
            ):
                _ = a @ b
            with self.assertRaisesRegex(GraphBuildError, "same device"):
                _ = a @ c
            graph.output(a)

    def test_arithmetic_broadcasts_from_the_right(self) -> None:
        """A `[D]` operand must follow the last dimension on either side, and a `[B]` one
        must be rejected rather than stretched along the wrong dimension."""
        x_type = TensorType(DType.float32, ["B", 8], GPU)
        types = [
            x_type,
            TensorType(DType.float32, [8], GPU),
            TensorType(DType.float32, ["B"], GPU),
        ]
        with Graph("arith", types) as graph:
            x, col, row = graph.inputs
            self.assertEqual((x * col).type, x_type)
            self.assertEqual((col + x).type, x_type)
            with self.assertRaises(GraphBuildError):
                _ = x * row
            graph.output(2.0 * x + 1.0)


class ModuleTests(unittest.TestCase):
    def test_every_parameter_becomes_one_argument_of_the_graph(self) -> None:
        """Catches a weight that is dropped because its name is taken, one that is bound
        twice because two modules share it, and children of a list that are missed."""

        class Model(Module[[Tensor, Tensor], Tensor]):
            def __init__(self) -> None:
                self.x = Linear(8, 8)
                # Becomes `x_weight`, as does the weight of `self.x`.
                self.x_weight = Tensor.declare([8])
                self.layers = ModuleList([Linear(8, 8), Linear(8, 8)])
                self.layers[1].weight = self.x.weight

            def forward(self, x: Tensor, bias: Tensor) -> Tensor:
                x = self.x(x) * self.x_weight + bias
                for layer in self.layers:
                    x = layer(x)
                return x

        model = Model()
        self.assertEqual(
            [name for name, _ in model.parameters],
            ["x_weight", "x.weight", "layers.0.weight"],
        )
        types = [
            TensorType(model.dtype, shape, model.device) for shape in (["B", 8], [8])
        ]
        graph = model.trace(*types)
        self.assertEqual(
            list(graph.parameters), ["x_weight", "x_weight_2", "layers_0_weight"]
        )
        self.assertEqual(
            [name for name, _ in graph.compile("mkg").inputs],
            ["x", "bias", *graph.parameters],
        )
        with self.assertRaises(TypeError):
            model.trace(types[0])

    def test_unbound_parameters_are_rejected(self) -> None:
        """A layer in a plain list is not a child, so its weight never reaches the graph.
        The error must say so."""

        class Model(Module[[Tensor], Tensor]):
            def __init__(self) -> None:
                self.layers = [Linear(8, 8)]

            def forward(self, x: Tensor) -> Tensor:
                return self.layers[0](x)

        model = Model()
        with self.assertRaisesRegex(GraphBuildError, "ModuleList"):
            model.trace(TensorType(model.dtype, ["B", 8], model.device))

    def test_operations_are_named_after_the_module_that_adds_them(self) -> None:
        """Catches lost or stale scopes, which make the IR of a large model unreadable."""
        mlp, x_type = relu_mlp()
        ir = mlp.trace(x_type).to_ir()
        for name in ("0.matmul", "1.relu", "2.matmul"):
            self.assertIn(f'"{name}"', ir)


class CompilerTests(unittest.TestCase):
    def test_emits_hopper_mojo_only_from_the_last_stage(self) -> None:
        """Catches result fields that are read in the wrong order, and IR of an earlier
        stage reaching codegen."""
        mlp, x_type = relu_mlp()
        graph = mlp.trace(x_type, name="mlp")

        emitted = graph.emit_mojo()
        self.assertIsInstance(emitted, EmittedMojo)
        self.assertEqual(emitted.graph_name, "mlp")
        self.assertEqual(emitted.smem_bytes, 160 * 1024)
        self.assertEqual(emitted.threads_per_cta, 384)
        self.assertEqual(emitted.register_budget_per_cta, 64512)
        self.assertEqual(emitted.num_task_families, 2)
        self.assertEqual(emitted.num_event_families, 1)
        self.assertIn("def mlp_megakernel(", emitted.source)
        self.assertIn("def launch_mlp_baseline(", emitted.source)

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(EmittedMojo.load(emitted.save(tmp)), emitted)
            manifest = Path(tmp) / "manifest.json"
            text = manifest.read_text("utf-8").replace(runtime_digest(), "other")
            manifest.write_text(text, "utf-8")
            with self.assertRaisesRegex(ValueError, "obelisk_rt"):
                EmittedMojo.load(tmp)

        for stage in (Stage.MKS, Stage.MKT_STAGE_A):
            with self.assertRaises(CompileError):
                graph.compile(stage).emit_mojo()

    def test_derives_weights_and_honours_rewrite_switches(self) -> None:
        """Catches parameters not reaching the compiler as such, switches wired to the
        wrong rewrite, and launcher buffers reported in the wrong order."""
        block = SwiGLUBlock(2048, 6144)
        x_type = TensorType(block.dtype, ["B", 2048], block.device)
        graph = block.trace(x_type, name="mlp")

        emitted = graph.emit_mojo()
        self.assertEqual(
            [(b.name, b.role, b.shape) for b in emitted.buffers],
            [
                ("x", BufferRole.INPUT, ("B", 2048)),
                ("mlp_down_proj_weight", BufferRole.WEIGHT, (6144, 2048)),
                ("mlp_init.out_0", BufferRole.DERIVED, (2048, 6144)),
                ("mlp_init.out_1", BufferRole.DERIVED, (2048, 6144)),
                ("output_0", BufferRole.OUTPUT, ("B", 2048)),
            ],
        )
        self.assertEqual(
            [b.name for b in emitted.init_buffers],
            ["norm_weight", "mlp_gate_proj_weight", "mlp_up_proj_weight"],
        )

        # Without AR1, `inv_rms` sits between the gain and the matmuls, so nothing is
        # derived and the norm stays a kernel of its own. Without AR2, only the gain
        # stays behind.
        def compile_fused(rewrites: Rewrites) -> tuple[int, bool]:
            fused = graph.compile("fused", rewrites=rewrites)
            return fused.to_ir().count("mkf.kernel"), fused.init is not None

        self.assertEqual(compile_fused(Rewrites()), (2, True))
        self.assertEqual(compile_fused(Rewrites(fold_weight_scales=False)), (2, False))
        kernels, _ = compile_fused(Rewrites(hoist_scales=False))
        self.assertGreater(kernels, 2)

    def test_dumps_every_stage(self) -> None:
        """Catches a stage that is missing from the dump."""
        mlp, x_type = relu_mlp()
        with tempfile.TemporaryDirectory() as tmp:
            out = mlp.trace(x_type).dump_stages(Path(tmp) / "stages")
            dumped = {path.stem for path in out.glob("*.plir")}
            self.assertEqual(dumped, {path.stem for path in out.glob("*.dot")})
        self.assertLessEqual(
            {
                "0-mkg",
                "1-lowered",
                "2-fused",
                "3-scheduled",
                "4-mkt-stage-a",
                "5-mkt-stage-b",
            },
            dumped,
        )

    def test_qwen3_decode_traces_and_compiles_for_tied_and_untied(self) -> None:
        """Catches regressions across Qwen3 (QK-norm + tied embeddings) and Llama-3/8B
        (untied lm_head, optional QK-norm) decode lowering."""
        for tied, qk_norm in ((True, True), (False, False)):
            cfg = Qwen3Config(
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=256,
                tie_word_embeddings=tied,
                qk_norm=qk_norm,
            )
            graph = Qwen3ForCausalLM(cfg).trace_decode(batch_size=1, max_seq_len=64)
            emitted = graph.emit_mojo(emit_baseline=False)
            # 1 gather + 5 per layer (qkv, attn, o, gate/up, down) + lm_head + argmax = 13.
            self.assertEqual(emitted.num_task_families, 5 * cfg.num_hidden_layers + 3)
            self.assertGreater(len(emitted.init_buffers), 0)
            # Attention updates the caches in place; the caller must not have to pass them.
            state = [b.name for b in emitted.buffers if b.role is BufferRole.STATE]
            self.assertEqual(state, [f"kv_caches_{i}" for i in range(4)])

    def test_qwen3_code_does_not_grow_with_depth(self) -> None:
        """Catches anything specific to one layer, such as a name, that leaks into the code of
        a task family. Layers would then stop sharing code, and the kernel would outgrow the
        instruction cache."""

        def num_functions(num_layers: int) -> int:
            graph = _tiny_qwen3(num_layers).trace_decode(max_seq_len=64)
            source = graph.emit_mojo(emit_baseline=False).source
            return source.count("_tasks[with_events: Bool]")

        self.assertEqual(num_functions(4), num_functions(7))

    def test_rejects_a_head_size_the_kernel_cannot_split(self) -> None:
        """Catches the attention kernel being emitted for a head size it would get wrong."""
        graph = _tiny_qwen3(1, head_dim=96).trace_decode(max_seq_len=64)
        with self.assertRaisesRegex(CompileError, "head_dim 96"):
            graph.emit_mojo()

    def test_attention_must_own_its_caches(self) -> None:
        """Catches a KV cache that something else reads or writes. Attention updates it in
        place, so the result would depend on which of them runs first."""
        gpu = DeviceRef.GPU()
        f32 = TensorType(DType.float32, [16, 32], gpu)
        types = [
            TensorType(DType.bfloat16, [1, 512], gpu),
            *[TensorType(DType.bfloat16, [16, 128], gpu)] * 2,
            f32,
            f32,
            TensorType(DType.int32, [1], gpu),
        ]

        def attend(qkv, k, v, cos, sin, pos):  # type: ignore[no-untyped-def]
            return ops.attention(
                qkv, k, v, cos, sin, pos, num_heads=4, num_kv_heads=2, head_dim=64
            )

        for case, reason in (
            ("shared by two layers", "it has 2 uses"),
            ("computed", "must be an input of the graph"),
        ):
            with self.subTest(case), self.assertRaisesRegex(VerificationError, reason):
                with Graph("attn", input_types=types) as graph:
                    qkv, k, v, *rest = graph.inputs
                    if case == "computed":
                        graph.output(attend(qkv, ops.relu(k), v, *rest))
                    else:
                        first = attend(qkv, k, v, *rest)
                        graph.output(ops.add(first, attend(qkv, k, v, *rest)))
                graph.compile("mkt_a")

    def test_task_graph_races_on_structured_tasks_are_rejected(self) -> None:
        """Catches the race verifier ignoring what attention and argmax tasks access."""
        text = _tiny_qwen3(2).trace_decode(max_seq_len=64).compile("mkt_a").to_ir()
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
            with self.subTest(reason), self.assertRaisesRegex(VerificationError, reason):
                parse_ir(mutated).verify()



class DocumentationTests(unittest.TestCase):
    def test_examples_run(self) -> None:
        """Catches examples in docstrings that no longer work."""
        marker = ".. code-block:: python\n"
        examples = 0
        for info in pkgutil.walk_packages(obelisk.__path__, "obelisk."):
            path = inspect.getsourcefile(importlib.import_module(info.name))
            assert path is not None
            for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
                # Every string literal, because some docstrings are assigned.
                if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                    continue
                for block in inspect.cleandoc(node.value).split(marker)[1:]:
                    code = "\n".join(_indented_lines(block))
                    with self.subTest(module=info.name, code=code):
                        exec(compile(textwrap.dedent(code), info.name, "exec"), {})
                    examples += 1
        self.assertGreater(examples, 0)


def _tiny_qwen3(num_layers: int, head_dim: int = 64) -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=head_dim,
            vocab_size=256,
        )
    )


def _tasks(text: str) -> list[str]:
    """The text of each task family of a task graph."""
    return re.findall(r"^    mkt\.tasks .*?^    \}", text, re.MULTILINE | re.DOTALL)


def _operands(task: str) -> list[str]:
    """The buffers and events passed to a task family."""
    found = re.search(r"\(([^)]*)\)", task)
    assert found
    return found[1].split(", ")


def _indented_lines(block: str) -> list[str]:
    """Returns the lines of ``block`` up to the first one that is not indented."""
    lines: list[str] = []
    for line in block.splitlines():
        if line and not line.startswith(" "):
            break
        lines.append(line)
    return lines


if __name__ == "__main__":
    unittest.main()
