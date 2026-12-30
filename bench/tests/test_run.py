"""From a workload to the report with the fake engine, and the result files of older versions."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from harness import run
from harness.config import Case
from harness.report import comparison, metrics_json, summary_markdown, write_report
from harness.results import load_results

SCHEMA_1 = {
    "schema": 1,
    "run_id": "old",
    "backend": {"name": "mpk", "kind": "mpk", "versions": {}},
    "model": "a/b",
    "model_info": {
        "weight_bytes_per_step": 3_441_149_952,
        "kv_bytes_per_token": 114_688,
    },
    "system": {
        "gpu": {
            "name": "g",
            "driver": "1",
            "cuda_driver_api": "1",
            "peak_hbm_bw": 3.35e12,
        }
    },
    "workload": {
        "batch_sizes": [4],
        "prompt_len": 64,
        "decode_len": 1024,
        "warmup": 2,
        "repeats": 1,
    },
    "points": [
        {
            "batch": 4,
            "prompt_tokens_observed": {"min": 1, "max": 1},
            "samples": [{"t_short_s": 0.1, "t_full_s": 2.146, "tpot_s": 0.002}],
        }
    ],
    "error": None,
}


class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_run_and_report_again(self) -> None:
        """An engine that is not installed is a recorded failure and does not cost the others."""
        # MPK runs only on NVIDIA GPUs, so a Mac that compares engines does not have it.
        run_dir = run.run("id", "context", ["mpk", "fake"], ["a/b"], self.dir)
        first = (run_dir / "summary.md").read_text()
        self.assertIn("not installed", first)
        (fake,) = (
            m
            for m in json.loads((run_dir / "metrics.json").read_text())
            if m["engine"] == "fake"
        )
        self.assertIsNone(fake["error"])
        self.assertEqual(len(fake["cases"]), 9)
        for point in fake["cases"]:
            self.assertEqual(point["differential_tpot_s"]["count"], 3 * 5)
            # The model of the fake engine: step_ms + batch * per_sequence_ms, with 1% of noise.
            expected = (2.0 + 0.05 * point["batch"]) / 1e3
            self.assertAlmostEqual(
                point["itl_s"]["p50"], expected, delta=expected * 0.02
            )
        write_report(run_dir)
        self.assertEqual((run_dir / "summary.md").read_text(), first)

    def test_schema_1(self) -> None:
        (self.dir / "mpk__a--b.json").write_text(json.dumps(SCHEMA_1))
        results = load_results(self.dir)
        (point,) = metrics_json(results)[0]["cases"]
        self.assertAlmostEqual(point["differential_tpot_s"]["p50"], 0.002)
        self.assertIsNone(point["itl_s"])
        summary = summary_markdown(results)
        self.assertIn("2.000 (55%)", summary)
        self.assertIn("not comparable", summary)

    def test_an_unknown_schema_is_refused(self) -> None:
        (self.dir / "a__b.json").write_text(json.dumps({"schema": 4}))
        with self.assertRaisesRegex(SystemExit, "schema 4"):
            load_results(self.dir)

    def test_engines_are_compared_within_a_round(self) -> None:
        """`b` failed in round 2, so round 2 of `a` has nothing to be compared with."""
        tpots = {
            ("a", 1): 1.0,
            ("a", 2): 9.0,
            ("a", 3): 1.0,
            ("b", 1): 2.0,
            ("b", 3): 2.0,
        }
        for (engine, number), tpot in {**tpots, ("b", 2): None}.items():
            point = {
                "batch": 1,
                "prompt_len": 8,
                "prompt_tokens_observed": {"min": 8, "max": 8},
                "peak_gpu_memory_bytes": None,
                "differential": [{"t_short_s": 0.0, "t_full_s": tpot}],
                "traces": [],
            }
            result = {
                **SCHEMA_1,
                "schema": 3,
                "round": number,
                "engine": {"name": engine, "kind": "openai_server"},
                "workload": {
                    "batch_sizes": [1],
                    "prompt_lens": [8],
                    "decode_len": 2,
                    "rounds": 3,
                },
                "points": [point] if tpot else [],
                "error": None if tpot else "crashed",
            }
            name = f"{engine}__m__round{number}.json"
            (self.dir / name).write_text(json.dumps(result))
        results = load_results(self.dir)
        self.assertEqual(results[1]["error"], "round 2: crashed")
        baseline, ratios = comparison(results)
        ratio = ratios["b"][Case(1, 8)]
        self.assertEqual((baseline, ratio.rounds), ("a", 2))
        self.assertAlmostEqual(ratio.mean, 2.0)

    def test_every_other_round_goes_backwards(self) -> None:
        self.assertEqual(
            run._schedule(["a", "b"], 3),
            [(1, "a"), (1, "b"), (2, "b"), (2, "a"), (3, "a"), (3, "b")],
        )
