"""Runs the Mojo emitted for a Qwen3 decode model. Skipped if `mojo` is not on `PATH`:

    pixi run python -m unittest obelisk.tests.test_qwen3_mojo

No NVIDIA GPU is needed. The reference for the whole model runs on the host against an
independent f64 definition; the attention, argmax and gather kernels run on this machine's GPU,
if it has one, against that reference; and the megakernel is cross-compiled to `sm_90a` PTX and
audited. Only `test_hopper.py`, on an H100, runs the whole megakernel.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from obelisk.artifact import RUNTIME_DIR
from obelisk.compiler import EmittedMojo
from obelisk.engine import InferenceSession
from obelisk.nn import Qwen3Config, Qwen3ForCausalLM

DIM = 256
HIDDEN = 512
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
VOCAB = 256
S_MAX = 16
POS = 2

# Independent f64 single-layer Qwen3 decode step at B=1, pos=2 (with 2 cached tokens).
CHECK = f"""
from std.math import cos as mcos, exp, sin as msin, sqrt
from std.random import random_float64, seed
from obelisk_rt.testing import assert_rows_close
from qwen3 import qwen3_init_host, reference_qwen3

comptime D = {DIM}
comptime H = {HIDDEN}
comptime HQ = {HEADS}
comptime HKV = {KV_HEADS}
comptime HD = {HEAD_DIM}
comptime HALF = HD // 2
comptime G = HQ // HKV
comptime QKV = (HQ + 2 * HKV) * HD
comptime KV = HKV * HD
comptime V = {VOCAB}
comptime S_MAX = {S_MAX}
comptime POS = {POS}


def random_bf16(n: Int, lo: Float64, hi: Float64) -> List[Float32]:
    var out = List[Float32]()
    for _ in range(n):
        out.append(random_float64(lo, hi).cast[DType.bfloat16]().cast[DType.float32]())
    return out^


def rms_norm_f64(x: List[Float64], w: List[Float32], eps: Float64) -> List[Float64]:
    var n = len(x)
    var sq = Float64(0.0)
    for i in range(n):
        sq += x[i] * x[i]
    var inv = 1.0 / sqrt(sq / Float64(n) + eps)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        out[i] = x[i] * inv * Float64(w[i])
    return out^


def main() raises:
    seed(42)
    var token_id: List[Float32] = [Float32(7)]
    var pos_list: List[Float32] = [Float32(POS)]

    var cos_tab = List[Float32](length=S_MAX * HALF, fill=0.0)
    var sin_tab = List[Float32](length=S_MAX * HALF, fill=0.0)
    for p in range(S_MAX):
        for i in range(HALF):
            var freq = 1.0 / (1000000.0 ** (2.0 * Float64(i) / Float64(HD)))
            cos_tab[p * HALF + i] = Float32(mcos(Float64(p) * freq))
            sin_tab[p * HALF + i] = Float32(msin(Float64(p) * freq))

    var k_cache_init = random_bf16(S_MAX * KV, -0.2, 0.2)
    var v_cache_init = random_bf16(S_MAX * KV, -0.2, 0.2)
    var embed = random_bf16(V * D, -0.2, 0.2)
    var in_norm = random_bf16(D, 0.5, 1.5)
    var qkv_w = random_bf16(D * QKV, -0.1, 0.1)
    var o_w = random_bf16(D * D, -0.1, 0.1)
    var q_norm = random_bf16(HD, 0.5, 1.5)
    var k_norm = random_bf16(HD, 0.5, 1.5)
    var post_norm = random_bf16(D, 0.5, 1.5)
    var gate_w = random_bf16(D * H, -0.1, 0.1)
    var up_w = random_bf16(D * H, -0.1, 0.1)
    var down_w = random_bf16(H * D, -0.1, 0.1)
    var final_norm = random_bf16(D, 0.5, 1.5)

    # Independent f64 reference.
    var x = List[Float64](length=D, fill=0.0)
    for i in range(D):
        x[i] = Float64(embed[7 * D + i])

    var h1 = rms_norm_f64(x, in_norm, 1e-6)
    var qkv = List[Float64](length=QKV, fill=0.0)
    for j in range(QKV):
        var acc = Float64(0.0)
        for i in range(D):
            acc += h1[i] * Float64(qkv_w[i * QKV + j])
        qkv[j] = acc

    var k_cache_ref = List[Float64](length=S_MAX * KV, fill=0.0)
    var v_cache_ref = List[Float64](length=S_MAX * KV, fill=0.0)
    for i in range(S_MAX * KV):
        k_cache_ref[i] = Float64(k_cache_init[i])
        v_cache_ref[i] = Float64(v_cache_init[i])

    var attn_out = List[Float64](length=D, fill=0.0)
    var scale = 1.0 / sqrt(Float64(HD))
    for h_kv in range(HKV):
        var k_head = List[Float64](length=HD, fill=0.0)
        for d in range(HD):
            k_head[d] = qkv[(HQ + h_kv) * HD + d]
        k_head = rms_norm_f64(k_head, k_norm, 1e-6)
        var k_rot = List[Float64](length=HD, fill=0.0)
        for d in range(HALF):
            var c = Float64(cos_tab[POS * HALF + d])
            var s = Float64(sin_tab[POS * HALF + d])
            k_rot[d] = k_head[d] * c - k_head[d + HALF] * s
            k_rot[d + HALF] = k_head[d + HALF] * c + k_head[d] * s
        for d in range(HD):
            k_cache_ref[POS * KV + h_kv * HD + d] = k_rot[d]
            v_cache_ref[POS * KV + h_kv * HD + d] = qkv[(HQ + HKV + h_kv) * HD + d]

        for g in range(G):
            var h_q = h_kv * G + g
            var q_head = List[Float64](length=HD, fill=0.0)
            for d in range(HD):
                q_head[d] = qkv[h_q * HD + d]
            q_head = rms_norm_f64(q_head, q_norm, 1e-6)
            var q_rot = List[Float64](length=HD, fill=0.0)
            for d in range(HALF):
                var c = Float64(cos_tab[POS * HALF + d])
                var s = Float64(sin_tab[POS * HALF + d])
                q_rot[d] = q_head[d] * c - q_head[d + HALF] * s
                q_rot[d + HALF] = q_head[d + HALF] * c + q_head[d] * s

            var scores = List[Float64](length=POS + 1, fill=0.0)
            var m = Float64(-1e30)
            for t in range(POS + 1):
                var dot = Float64(0.0)
                for d in range(HD):
                    dot += q_rot[d] * k_cache_ref[t * KV + h_kv * HD + d]
                scores[t] = dot * scale
                if scores[t] > m:
                    m = scores[t]
            var denom = Float64(0.0)
            for t in range(POS + 1):
                scores[t] = exp(scores[t] - m)
                denom += scores[t]
            for d in range(HD):
                var acc = Float64(0.0)
                for t in range(POS + 1):
                    acc += (scores[t] / denom) * v_cache_ref[t * KV + h_kv * HD + d]
                attn_out[h_q * HD + d] = acc

    for j in range(D):
        var acc = x[j]
        for i in range(D):
            acc += attn_out[i] * Float64(o_w[i * D + j])
        x[j] = acc

    var h2 = rms_norm_f64(x, post_norm, 1e-6)
    var mlp_mid = List[Float64](length=H, fill=0.0)
    for h in range(H):
        var gv = Float64(0.0)
        var uv = Float64(0.0)
        for i in range(D):
            gv += h2[i] * Float64(gate_w[i * H + h])
            uv += h2[i] * Float64(up_w[i * H + h])
        mlp_mid[h] = (gv / (1.0 + exp(-gv))) * uv
    for j in range(D):
        var acc = x[j]
        for h in range(H):
            acc += mlp_mid[h] * Float64(down_w[h * D + j])
        x[j] = acc

    var h3 = rms_norm_f64(x, final_norm, 1e-6)
    var expected_logits = List[Float32](length=V, fill=0.0)
    for j in range(V):
        var acc = Float64(0.0)
        for i in range(D):
            acc += h3[i] * Float64(embed[j * D + i])
        expected_logits[j] = Float32(acc)

    var derived = qwen3_init_host(embed, in_norm, qkv_w, post_norm, gate_w, up_w, final_norm)
    var k_cache = k_cache_init.copy()
    var v_cache = v_cache_init.copy()
    var got_logits = List[Float32]()
    reference_qwen3(
        token_id,
        pos_list,
        cos_tab,
        sin_tab,
        k_cache,
        v_cache,
        embed,
        o_w,
        q_norm,
        k_norm,
        down_w,
        derived[0],
        derived[1],
        derived[2],
        derived[3],
        got_logits,
    )
    assert_rows_close("Qwen3 logits", got_logits, expected_logits, V, [0], 4e-2)
"""


MOJO = shutil.which("mojo")


@unittest.skipIf(MOJO is None, "mojo is not on PATH; use `pixi run`")
class Qwen3MojoTests(unittest.TestCase):
    emitted: EmittedMojo
    dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cfg = Qwen3Config(
            hidden_size=DIM,
            intermediate_size=HIDDEN,
            num_hidden_layers=1,
            num_attention_heads=HEADS,
            num_key_value_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            vocab_size=VOCAB,
            tie_word_embeddings=True,
            qk_norm=True,
        )
        model = Qwen3ForCausalLM(cfg, return_logits=True)
        graph = model.trace_decode(batch_size=1, max_seq_len=S_MAX, name="qwen3")
        cls.emitted = graph.emit_mojo(emit_checks=True)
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

    def _audit(self, graph: str) -> None:
        (Path(self.dir.name) / "audit.mojo").write_text(
            f"from {graph} import audit_{graph}\n\n\ndef main() raises:\n    audit_{graph}()\n",
            encoding="utf-8",
        )
        self.assertIn(f"PTX Audit: {graph}_megakernel", self._run("audit.mojo"))

    def test_matches_the_definition(self) -> None:
        """Catches bugs in embedding gather, QK-norm, RoPE, KV-cache append, GQA attention,
        residual wiring, AR1/AR2 folding, or tied LM-head transpose."""
        (Path(self.dir.name) / "check.mojo").write_text(CHECK, encoding="utf-8")
        self._run("check.mojo")

    def test_kernels_compile_for_hopper(self) -> None:
        """Catches emitted Qwen3 megakernel + baseline Mojo that fails to compile to
        sm_90a PTX or spills accumulators."""
        self._audit("qwen3")

    def test_structured_kernels_match_the_reference_on_a_gpu(self) -> None:
        """Catches races between warps and wrong tiling in the attention, argmax and gather
        kernels, which neither the host reference nor the PTX audit can see."""
        source = Path(__file__).with_name("structured_kernels.mojo")
        shutil.copy(source, self.dir.name)
        if "no GPU" in self._run(source.name):
            self.skipTest("this machine has no GPU")

    def test_python_module_builds_for_hopper(self) -> None:
        """Catches launchers, launch tables or a Python binding that do not compile. Mojo only
        instantiates them for an NVIDIA GPU, so it would first show on the H100."""
        session = InferenceSession(cache_dir=self.dir.name)
        compiled = session.compile(self.emitted, target_accelerator="sm_90")
        self.assertTrue(compiled.library.is_file())

    def test_argmax_head_compiles_for_hopper(self) -> None:
        """Catches emitted argmax task family failing sm_90a PTX compilation or spilling."""
        cfg = Qwen3Config(
            hidden_size=DIM,
            intermediate_size=HIDDEN,
            num_hidden_layers=1,
            num_attention_heads=HEADS,
            num_key_value_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            vocab_size=VOCAB,
            tie_word_embeddings=True,
            qk_norm=True,
        )
        emitted = (
            Qwen3ForCausalLM(cfg, return_logits=False)
            .trace_decode(batch_size=1, max_seq_len=S_MAX, name="qwen3_tok")
            .emit_mojo(emit_checks=True)
        )
        emitted.save(self.dir.name)
        self._audit("qwen3_tok")


if __name__ == "__main__":
    unittest.main()
