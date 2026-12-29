"""Tests of graphs, modules and the compiler behind them:

pixi run python -m unittest obelisk.tests.test_frontend
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import obelisk
from obelisk.artifact import BufferRole, EmittedMojo, runtime_digest
from obelisk.compiler import Rewrites, Stage, parse_ir
from obelisk.dtype import DType
from obelisk.errors import CompileError, GraphBuildError, VerificationError
from obelisk.graph import DeviceRef, Graph, TensorType, ops
from obelisk.nn import (
    Linear,
    Module,
    ModuleList,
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
        x_type = TensorType(DType.float16, [4, 4], GPU)
        with self.assertRaises(VerificationError), Graph("incomplete", [x_type]):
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
        x_type = TensorType(model.dtype, ["B", 8], model.device)
        bias_type = TensorType(model.dtype, [8], model.device)
        graph = model.trace(x_type, bias_type)
        self.assertEqual(
            list(graph.parameters), ["x_weight", "x_weight_2", "layers_0_weight"]
        )
        self.assertEqual(
            [name for name, _ in graph.compile("mkg").inputs],
            ["x", "bias", *graph.parameters],
        )
        with self.assertRaises(TypeError):
            model.trace(x_type)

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
        ir = graph.compile("mkt").to_ir()
        self.assertEqual(emitted.graph_name, "mlp")
        self.assertIn(f"SMEM_BYTES = {emitted.smem_bytes}\n", emitted.source)
        self.assertIn(f"THREADS_PER_CTA = {emitted.threads_per_cta}\n", emitted.source)
        self.assertIn(f"{emitted.register_budget_per_cta} regs/CTA", emitted.source)
        self.assertEqual(emitted.num_task_families, ir.count("mkt.tasks "))
        self.assertEqual(emitted.num_event_families, ir.count("= mkt.events "))
        self.assertIn("def mlp_megakernel(", emitted.source)
        self.assertIn("def launch_mlp_baseline(", emitted.source)

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(EmittedMojo.load(emitted.save(tmp)), emitted)
            manifest = Path(tmp) / "manifest.json"
            text = manifest.read_text("utf-8").replace(runtime_digest(), "other")
            manifest.write_text(text, "utf-8")
            with self.assertRaisesRegex(ValueError, "runtime"):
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

    def test_index_reads_have_the_dtype_of_the_indices(self) -> None:
        """Catches 64-bit indices that a kernel reads as 32-bit ones. Every second one would
        then be the upper half of the one before it, and select the first matrix."""
        types = [
            TensorType(DType.bfloat16, [4, 2, 256], GPU),
            TensorType(DType.bfloat16, [8, 256, 256], GPU),
            TensorType(DType.int64, [4, 2], GPU),
        ]
        with Graph("experts", types) as graph:
            x, weights, experts = graph.inputs
            graph.output(ops.vecmat(x, ops.take(weights, experts)))
        reads = [
            line
            for line in graph.emit_mojo().source.splitlines()
            if "var index0" in line
        ]
        self.assertTrue(reads)
        for read in reads:
            self.assertIn("DType.int64", read)

    def test_scalar_result_is_an_error_and_no_panic(self) -> None:
        """Catches code that takes the number of rows from a shape without dimensions. A panic
        of the compiler is not an ``Exception`` in Python."""
        x_type = TensorType(DType.float16, [64], GPU)
        with Graph("total", [x_type]) as graph:
            graph.output(ops.sum(graph.inputs[0]))
        with self.assertRaises(CompileError):
            graph.emit_mojo()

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


class PackageTests(unittest.TestCase):
    def test_importing_does_not_load_the_compiler(self) -> None:
        """Catches an import that would make GPU machines need the Rust extension, or `rich`.
        They convert checkpoints and run megakernels with only Mojo and numpy."""
        code = """if True:
            import sys
            sys.modules["rich"] = None  # Importing it now fails.
            import obelisk.engine
            import obelisk.pipelines.architectures.decoder_common.weight_adapters
            import obelisk.pipelines.architectures.llama3
            import obelisk.tests.test_megakernels
            sys.exit("obelisk._native" in sys.modules)
        """
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)

    def test_the_compiler_of_the_environment_variable_wins(self) -> None:
        """Catches an installed compiler that is used in place of the one asked for."""
        code = """if True:
            import importlib.machinery, os, sys, types
            installed = types.ModuleType("obelisk._obelisk")
            installed.__spec__ = importlib.machinery.ModuleSpec(installed.__name__, None)
            installed.NativeContext = None
            sys.modules[installed.__name__] = installed
            from obelisk.errors import NativeLibraryError
            os.environ["OBELISK_EXT_LIB"] = "/no/such/compiler.so"
            try:
                import obelisk._native
            except NativeLibraryError:
                sys.exit(0)
            sys.exit(1)
        """
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)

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
