"""Runs the Mojo emitted for a SwiGLU block. Skipped if `mojo` is not on `PATH`:

    pixi run python -m unittest obelisk.tests.test_swiglu_mojo

No GPU is needed: the elementwise math, the init step and the graph's wiring run on the host,
and the kernels are cross-compiled to `sm_90a` PTX. The tiling and synchronisation of the
kernels are only exercised by `test_hopper.py`, on an H100.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from obelisk.compiler import EmittedMojo
from obelisk.artifact import RUNTIME_DIR
from obelisk.graph import TensorType
from obelisk.nn import SwiGLUBlock

DIM, HIDDEN, BATCH = 256, 512, 4

# SwiGLU written out from its definition, in f64 and on the weights before any rewrite.
CHECK = f"""
from std.math import exp, sqrt
from std.random import random_float64, seed
from obelisk_rt.testing import assert_rows_close
from swiglu import reference_swiglu, swiglu_init_host

comptime D = {DIM}
comptime H = {HIDDEN}
comptime B = {BATCH}


def random_bf16(n: Int, lo: Float64, hi: Float64) -> List[Float32]:
    var out = List[Float32]()
    for _ in range(n):
        out.append(random_float64(lo, hi).cast[DType.bfloat16]().cast[DType.float32]())
    return out^


def main() raises:
    seed(0)
    var gain = random_bf16(D, 0.5, 1.5)
    var gate = random_bf16(D * H, -0.1, 0.1)
    var up = random_bf16(D * H, -0.1, 0.1)
    var down = random_bf16(H * D, -0.1, 0.1)
    # Rows of very different sizes: using another row's norm would show.
    var x = List[Float32]()
    var scales: List[Float64] = [0.01, 0.1, 1.0, 3.0]
    for r in range(B):
        x.extend(random_bf16(D, -scales[r], scales[r]))

    var expected = List[Float32](length=B * D, fill=0.0)
    for r in range(B):
        var mean_square = Float64(0)
        for i in range(D):
            mean_square += Float64(x[r * D + i]) ** 2 / D
        var rms = sqrt(mean_square + 1e-6)
        var hidden = List[Float64](length=H, fill=0.0)
        for h in range(H):
            var g = Float64(0)
            var u = Float64(0)
            for i in range(D):
                var normed = Float64(x[r * D + i]) / rms * Float64(gain[i])
                g += normed * Float64(gate[i * H + h])
                u += normed * Float64(up[i * H + h])
            hidden[h] = g / (1.0 + exp(-g)) * u
        for j in range(D):
            var y = Float64(x[r * D + j])
            for h in range(H):
                y += hidden[h] * Float64(down[h * D + j])
            expected[r * D + j] = Float32(y)

    var derived = swiglu_init_host(gain, gate, up)
    var got = List[Float32]()
    reference_swiglu(x, down, derived[0], derived[1], got, B)
    assert_rows_close("SwiGLU", got, expected, D, [0, 1, 2, 3], 2e-2)
"""


MOJO = shutil.which("mojo")


@unittest.skipIf(MOJO is None, "mojo is not on PATH; use `pixi run`")
class SwiGLUMojoTests(unittest.TestCase):
    emitted: EmittedMojo
    dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        block = SwiGLUBlock(DIM, HIDDEN)
        x_type = TensorType(block.dtype, ["B", DIM], device=block.device)
        cls.emitted = block.trace(x_type, name="swiglu").emit_mojo(emit_checks=True)
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.emitted.save(cls.dir.name)

    def _run(self, file: str) -> str:
        assert MOJO is not None
        done = subprocess.run(
            [MOJO, "run", "-I", str(RUNTIME_DIR), file],
            cwd=self.dir.name,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def test_matches_the_definition(self) -> None:
        """Catches a rewrite, an epilogue or an init step that computes something else, e.g.
        SiLU on the wrong branch or a gain folded along the wrong axis."""
        (Path(self.dir.name) / "check.mojo").write_text(CHECK, encoding="utf-8")
        self._run("check.mojo")

    def test_kernels_compile_for_hopper(self) -> None:
        """Catches emitted kernels that do not compile, or that spill accumulators."""
        (Path(self.dir.name) / "audit.mojo").write_text(
            "from swiglu import audit_swiglu\n\n\ndef main() raises:\n    audit_swiglu()\n",
            encoding="utf-8",
        )
        self.assertIn("PTX Audit: swiglu_megakernel", self._run("audit.mojo"))


if __name__ == "__main__":
    unittest.main()
