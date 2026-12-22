"""Focused integration tests for the Obelisk Python frontend (`obelisk/` + `compiler/capi`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import obelisk
from obelisk import (
    CompileError,
    DType,
    Device,
    EmittedMojo,
    Graph,
    GraphBuildError,
    Parameter,
    Stage,
    TensorType,
    VerificationError,
    nn,
    ops,
    parse_ir,
)


class FrontendTests(unittest.TestCase):
    def test_max_style_hero1_roundtrip_and_full_pipeline(self) -> None:
        """Exercises MAX-style Graph building, Rust type readback, IR round-trip,
        and non-destructive compilation across every stage through mkt Stage B."""
        x_ty = TensorType(DType.F16, ["B", 4096], Device.gpu(0))
        w_ty = TensorType(DType.F16, [4096, 4096], Device.gpu(0))

        with Graph("mlp", input_types={"x": x_ty, "w1": w_ty, "w2": w_ty}) as g:
            x, w1, w2 = g.inputs
            h = x @ w1
            self.assertEqual(h.shape, ("B", 4096))
            self.assertEqual(h.dtype, DType.F16)
            self.assertEqual(h.device, Device.gpu(0))

            a = h.relu()
            y = a @ w2
            g.output(y)

        # Round-trip: print -> parse -> verify in Rust.
        mkg_ir = g.to_ir()
        reparsed = parse_ir(mkg_ir)
        reparsed.verify()

        # Non-destructive compilation across stages.
        mkf = g.compile(Stage.MKF)
        fused = g.compile("fused")
        mks = g.compile("mks")
        mkt_a = g.compile("mkt_stage_a")
        mkt_b = g.compile("mkt")

        for artifact in (mkf, fused, mks, mkt_a, mkt_b):
            artifact.verify()
            self.assertTrue(artifact.to_ir())

        # Original mkg graph must remain intact after lowering clones.
        self.assertEqual(g.to_ir(), mkg_ir)
        self.assertIn("mkf.kernel", fused.to_ir())
        self.assertIn("mkt.role", mkt_b.to_ir())

    def test_pytorch_module_hero1_binds_parameters_dedups_tied_weights_and_traces(self) -> None:
        """Exercises PyTorch-style nn.Module tracing, parameter binding/dedup,
        provenance scoping, and full pipeline DOT/PLIR trace output."""

        class MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(4096, 4096, dtype=DType.F16)
                self.act = nn.ReLU()
                self.fc2 = nn.Linear(4096, 4096, dtype=DType.F16)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))

        mlp = MLP()
        # Outside a trace, parameters remain inspectable Parameter specs.
        self.assertIsInstance(mlp.fc1.weight, Parameter)
        self.assertEqual(mlp.fc1.weight.shape, (4096, 4096))

        x_ty = TensorType(DType.F16, ["B", 4096], Device.gpu(0))
        graph = obelisk.trace(mlp, {"x": x_ty}, name="mlp")

        self.assertEqual(len(graph.user_inputs), 1)
        self.assertEqual(len(graph.inputs), 3)
        self.assertEqual(graph.input_names, ("x", "fc1_weight", "fc2_weight"))

        # Must lower all the way to warp-specialized mkt.
        mkt = graph.compile("mkt")
        mkt.verify()
        self.assertIn("mkt.role", mkt.to_ir())

        # Tied weights (same Parameter referenced twice) should bind to one graph input.
        class TiedMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = Parameter((4096, 4096), dtype=DType.F16)
                self.w_alias = self.w

            def forward(self, x):
                return ops.relu(x @ self.w) @ self.w_alias

        tied = obelisk.trace(TiedMLP(), {"x": x_ty}, name="tied_mlp")
        self.assertEqual(len(tied.inputs), 2)

        # Full trace export writes all 6 pipeline stage snapshots.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = graph.trace(Path(tmp) / "hero1")
            for stage in (
                "0-mkg",
                "1-lowered",
                "2-fused",
                "3-scheduled",
                "4-mkt-stage-a",
                "5-mkt-stage-b",
            ):
                self.assertTrue((out_dir / f"{stage}.plir").is_file(), f"missing {stage}.plir")
                self.assertTrue((out_dir / f"{stage}.dot").is_file(), f"missing {stage}.dot")

    def test_explicit_matmul_result_dtype_and_batch_broadcast(self) -> None:
        """Verifies explicit result_dtype forwarding and Rust shape readback for
        mixed symbolic + static batch broadcasting."""
        a_ty = TensorType(DType.BF16, ["B", 1, 4, "K"], Device.gpu(0))
        b_ty = TensorType(DType.BF16, [2, "K", 8], Device.gpu(0))

        with Graph("batched_mm", input_types={"a": a_ty, "b": b_ty}) as g:
            a, b = g.inputs
            y = ops.matmul(a, b, dtype=DType.F32)
            self.assertEqual(y.shape, ("B", 2, 4, 8))
            self.assertEqual(y.dtype, DType.F32)
            g.output(y)

        parse_ir(g.to_ir()).verify()

    def test_rejects_outside_graph_and_cross_graph_operands(self) -> None:
        """Guards against calling ops without an active Graph or mixing handles across Graphs."""
        t = TensorType(DType.F16, [4, 4], Device.gpu(0))
        g1 = Graph("g1", forward=lambda x: x.relu(), input_types=[t])

        with self.assertRaises(GraphBuildError):
            ops.relu(g1.inputs[0])

        with self.assertRaises(GraphBuildError):
            with Graph("g2", input_types=[t]) as g2:
                _ = ops.relu(g1.inputs[0])
                g2.output(g2.inputs[0])

    def test_missing_output_raises_and_resets_active_graph(self) -> None:
        """Exiting `with Graph(...)` without `output()` must fail verification
        and still clean up CURRENT_GRAPH."""
        t = TensorType(DType.F16, [4, 4], Device.gpu(0))
        with self.assertRaises(VerificationError):
            with Graph("incomplete", input_types=[t]):
                pass

        # CURRENT_GRAPH must be cleanly reset after failure.
        with self.assertRaises(GraphBuildError):
            obelisk.current_graph()

    def test_propagates_rust_shape_device_and_unbound_param_errors(self) -> None:
        """Surfaces dialect-mkg shape/device rejections and unbound Module parameter errors."""
        a_ty = TensorType(DType.F16, [4, 8], Device.gpu(0))
        b_bad_shape = TensorType(DType.F16, [16, 4], Device.gpu(0))
        b_bad_dev = TensorType(DType.F16, [8, 4], Device.gpu(1))

        with self.assertRaises(GraphBuildError) as shape_err:
            Graph("bad_shape", forward=lambda a, b: a @ b, input_types=[a_ty, b_bad_shape])
        self.assertIn("contracted dimensions differ", str(shape_err.exception))

        with self.assertRaises(GraphBuildError) as dev_err:
            Graph("bad_dev", forward=lambda a, b: a @ b, input_types=[a_ty, b_bad_dev])
        self.assertIn("same device", str(dev_err.exception))

        layer = nn.Linear(8, 4, dtype=DType.F16)
        with self.assertRaises(GraphBuildError) as unbound_err:
            with Graph("manual", input_types=[a_ty]) as g:
                g.output(layer(g.inputs[0]))
        self.assertIn("not bound", str(unbound_err.exception))

    def test_hero1_emit_hopper_mojo_and_stage_a_rejection(self) -> None:
        """Verifies full Hero 1 Python -> mkg -> mkf -> mks -> mkt Stage B -> Hopper Mojo
        emission, file export, and rejection of non-Stage-B graphs."""

        class MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(4096, 4096, dtype=DType.F16)
                self.act = nn.ReLU()
                self.fc2 = nn.Linear(4096, 4096, dtype=DType.F16)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))

        x_ty = TensorType(DType.F16, ["B", 4096], Device.gpu(0))
        graph = obelisk.trace(MLP(), {"x": x_ty}, name="mlp")

        emitted = graph.emit_mojo(num_sms=132, group_m=8)
        self.assertIsInstance(emitted, EmittedMojo)
        self.assertEqual(emitted.graph_name, "mlp")
        self.assertEqual(emitted.smem_bytes, 192 * 1024)
        self.assertEqual(emitted.threads_per_cta, 384)
        self.assertEqual(emitted.register_budget_per_cta, 64512)
        self.assertEqual(emitted.num_task_families, 2)
        self.assertEqual(emitted.num_event_families, 1)
        self.assertIn("def mlp_megakernel(", emitted.source)
        self.assertIn("def run_mlp_baseline(", emitted.source)

        with tempfile.TemporaryDirectory() as tmp:
            mojo_path = emitted.write(Path(tmp) / "hero1.mojo")
            self.assertTrue(mojo_path.is_file())
            self.assertEqual(mojo_path.read_text(encoding="utf-8"), emitted.source)
            # The kernel only compiles with its runtime module beside it.
            self.assertTrue((Path(tmp) / "obelisk_sm90.mojo").is_file())

        # Stage-A (unspecialized) and mks graphs must be rejected by emit_mojo.
        with self.assertRaises(CompileError):
            graph.compile(Stage.MKT_STAGE_A).emit_mojo()
        with self.assertRaises(CompileError):
            graph.compile(Stage.MKS).emit_mojo()


if __name__ == "__main__":
    unittest.main()
