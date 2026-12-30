"""Tests of the engine and the Mojo runtime. Skipped if `mojo` is not on `PATH`:

    pixi run python -m unittest obelisk.tests.test_engine

The engine runs a small graph written by hand (`toy.mojo`), on whatever GPU this machine has.
Whole megakernels need an H100 or B200: see `test_megakernels.py`.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from obelisk import engine
from obelisk.artifact import BufferRole, BufferSpec, EmittedMojo, TaskFamilySpec
from obelisk.dtype import DType
from obelisk.engine import BuildError, CompiledModel, InferenceSession
from obelisk.tests.mojo_host import MOJO, TESTS_DIR, run_mojo


def toy(source: str) -> EmittedMojo:
    """Describes the graph that `toy.mojo` runs, with ``source`` in its place."""

    def spec(name: str, role: BufferRole) -> BufferSpec:
        return BufferSpec(name, DType.float32, ("N",), role)

    w = spec("w", BufferRole.WEIGHT)
    return EmittedMojo(
        source=source,
        graph_name="toy",
        buffers=(
            spec("x", BufferRole.INPUT),
            w,
            spec("scale", BufferRole.DERIVED),
            spec("total", BufferRole.STATE),
            spec("y", BufferRole.OUTPUT),
        ),
        init_buffers=(spec("gain", BufferRole.WEIGHT), w),
        symbolic_dims=("N",),
        smem_bytes=0,
        threads_per_cta=0,
        register_budget_per_cta=0,
        task_families=(TaskFamilySpec("task_0", "gemm", 0, None),),
        num_event_families=0,
    )


@unittest.skipIf(MOJO is None, "mojo is not on PATH; use `pixi run`")
class EngineTests(unittest.TestCase):
    session: InferenceSession
    compiled: CompiledModel

    @classmethod
    def setUpClass(cls) -> None:
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from max.driver import accelerator_count as n; print(n())",
            ],
            capture_output=True,
            text=True,
        )
        if done.stdout.strip() in ("", "0"):
            raise unittest.SkipTest("this machine has no GPU")
        cache = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cache.cleanup)
        cls.session = InferenceSession(cache_dir=cache.name)
        cls.compiled = cls.session.compile(
            toy((TESTS_DIR / "toy.mojo").read_text("utf-8"))
        )

    def setUp(self) -> None:
        self.x = np.arange(4, dtype=np.float32)
        self.weights = {
            "w": np.array([1, 2, 3, 4], np.float32),
            "gain": np.array([5, 5, 5, 5], np.float32),
        }
        self.scaled = self.weights["w"] * (self.weights["w"] + self.weights["gain"])

    def test_runs_with_weights_derived_weights_and_state(self) -> None:
        """Catches buffers bound in the wrong order, an init step that does not run or reads
        the wrong weights, and state that is not zeroed or not kept between runs."""
        model = self.session.init(
            self.compiled, weights_registry=self.weights, dim_sizes={"N": 4}
        )
        self.assertEqual([spec.name for spec in model.inputs], ["x"])
        for runs in (1, 2):
            (y,) = model.execute(self.x)
            np.testing.assert_array_equal(y, runs * self.x * self.scaled)
        np.testing.assert_array_equal(model.read("total"), 2 * self.x)

    def test_fixed_inputs_and_separate_kernels(self) -> None:
        """Catches an input from the registry that is still asked for or never uploaded, and
        the launch mode being ignored. Transposed views must be copied, not read as is."""
        x = np.stack([self.x, self.x], axis=1)[:, 0]
        model = self.session.init(
            self.compiled,
            weights_registry={**self.weights, "x": x},
            dim_sizes={"N": 4},
            separate_kernels=True,
        )
        (y,) = model.execute()
        np.testing.assert_array_equal(y, -self.x * self.scaled)

    def test_starts_runs_before_the_last_is_done(self) -> None:
        """Catches runs that share host memory, so that one returns the result of another, and
        an output that reaches the next run late or from the wrong buffer."""
        model = self.session.init(
            self.compiled, weights_registry=self.weights, dim_sizes={"N": 4}
        )
        runs = [model.start(self.x)]
        for _ in range(3):
            runs.append(model.start(runs[-1].outputs[0]))
        with self.assertRaisesRegex(ValueError, "not from the last run"):
            model.start(runs[0].outputs[0])
        x, total = self.x, np.zeros(4, np.float32)
        for run in runs:
            total = total + x
            x = total * self.scaled
            (y,) = run.wait()
            np.testing.assert_array_equal(y, x)

    def test_reads_task_records(self) -> None:
        """Catches records that are read with SMs and words swapped, or from another place."""
        model = self.session.init(
            self.compiled, weights_registry=self.weights, dim_sizes={"N": 4}
        )
        model.execute(self.x)
        with mock.patch.object(engine.Timeline, "from_words") as from_words:
            model.timeline()
        words, families = from_words.call_args.args
        self.assertEqual(words.shape, (2, 1))
        np.testing.assert_array_equal(words.view(np.float32).ravel(), self.x)
        self.assertEqual(families, self.compiled.emitted.task_families)

    def test_rejects_arrays_that_do_not_match(self) -> None:
        """Catches a missing check: the copy to the GPU would read past the end of the array,
        or a misspelt weight would leave zeros in the model."""

        def init(**weights: np.ndarray) -> None:
            registry = {**self.weights, **weights}
            self.session.init(
                self.compiled, weights_registry=registry, dim_sizes={"N": 4}
            )

        with self.assertRaisesRegex(ValueError, "`w`"):
            init(w=np.zeros(3, np.float32))
        with self.assertRaisesRegex(ValueError, "`gain`"):
            init(gain=np.zeros(4, np.float64))
        with self.assertRaisesRegex(KeyError, "wieght"):
            init(wieght=np.zeros(4, np.float32))
        with self.assertRaisesRegex(KeyError, "gain"):
            self.session.init(
                self.compiled,
                weights_registry={"w": self.weights["w"]},
                dim_sizes={"N": 4},
            )

    def test_reports_mojo_errors(self) -> None:
        """Catches a failed build that is cached, or whose reason is lost."""
        for _ in range(2):
            with self.assertRaisesRegex(BuildError, "no_such_name"):
                self.session.compile(toy("def f():\n    no_such_name()\n"))


class CacheTests(unittest.TestCase):
    def test_machines_with_different_gpus_do_not_share_a_library(self) -> None:
        """Catches loading what was built for the GPU of another machine from a shared cache."""
        libraries = set()
        for gpu in ("NVIDIA H100 PCIe", "NVIDIA H200"):
            with (
                mock.patch.object(engine, "_gpu_names", return_value=gpu),
                mock.patch.object(engine, "_build"),
            ):
                session = InferenceSession(cache_dir="unused")
                libraries.add(session.compile(toy("")).library)
        self.assertEqual(len(libraries), 2)


@unittest.skipIf(MOJO is None, "mojo is not on PATH; use `pixi run`")
class RuntimeTests(unittest.TestCase):
    def test_primitives(self) -> None:
        """Runs `runtime_primitives.mojo`, whose tests say what they catch."""
        run_mojo(TESTS_DIR / "runtime_primitives.mojo")


if __name__ == "__main__":
    unittest.main()
