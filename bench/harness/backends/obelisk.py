"""Obelisk: a megakernel per batch size, each run by a process of its own.

`bench/obelisk_emit.py` writes the Mojo on the laptop. Here it is built, given the
checkpoint's weights, checked against HuggingFace's tokens, and only then timed.

`obelisk_driver.py` runs it, in another process because a kernel that deadlocks never
returns: only killing its process ends the wait.

The graph decodes one position per run and there is no prefill graph yet, so a prompt is
fed token by token. That makes T(1) slow, but it cancels in the differential TPOT.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import golden
from ..modelinfo import find_snapshot
from ..protocol import GenResult
from ..subproc import LineProcess
from . import obelisk_weights

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession


class Obelisk:
    def __init__(
        self,
        *,
        model: str,
        launch: str,
        batches: list[int],
        max_model_len: int,
        check_margin: float,
        request_timeout_s: float,
        bench_root: Path,
        hf_home: Path,
        log_path: Path,
    ):
        slug = model.replace("/", "--")
        self.model = model
        self.launch = launch
        self.batches = batches
        self.check_margin = check_margin
        self.request_timeout_s = request_timeout_s
        self.artifacts = bench_root / "artifacts" / slug
        self.bench_root = bench_root
        self.weights = bench_root / "weights" / slug
        self.golden_path = bench_root / "golden" / f"{slug}.json"
        self.log_path = log_path
        self.manifest = json.loads((self.artifacts / "manifest.json").read_text())
        self.vocab_size = self.manifest["config"]["vocab_size"]
        self.checks: dict[str, dict] = {}
        self.build_s: float | None = None
        self.driver: Driver | None = None
        self.batch: int | None = None

        if self.manifest["max_seq_len"] < max_model_len:
            raise RuntimeError("the megakernel was compiled for a shorter context than max_model_len")
        snapshot = find_snapshot(model, hf_home)
        if snapshot is None:
            raise RuntimeError(f"no checkpoint of {model} under {hf_home}")
        self.snapshot = snapshot

    def describe(self) -> dict:
        return {
            "launch": self.launch,
            "compiler_revision": self.manifest["compiler_revision"],
            "kernels": self.manifest["kernels"],
            "mojo_build_s": self.build_s,
            "matches_huggingface": self.checks,
        }

    # ── lifecycle ───────────────────────────────────────────────────────────
    def start(self) -> None:
        self._test()
        obelisk_weights.convert(self.manifest, self.snapshot, self.weights)
        t0 = time.monotonic()
        with ThreadPoolExecutor() as pool:
            list(pool.map(self._build, self.batches))
        self.build_s = time.monotonic() - t0

    def stop(self) -> None:
        if self.driver is not None:
            self.driver.stop()
        self.driver, self.batch = None, None

    def _test(self) -> None:
        """Runs small graphs first: they show in seconds which part of a megakernel is broken."""
        done = subprocess.run(
            [sys.executable, "-m", "unittest", "obelisk.tests.test_hopper"],
            cwd=self.bench_root, env={**os.environ, "OBELISK_ARTIFACTS": str(self.artifacts.parent / "tests")},
            capture_output=True, text=True, timeout=self.request_timeout_s,
        )
        print(done.stderr[-4000:], flush=True)
        if done.returncode != 0:
            raise RuntimeError("the megakernel tests failed")

    def _build(self, batch: int) -> None:
        """Fills the session's cache, from which the driver loads the megakernel."""
        InferenceSession().compile(EmittedMojo.load(self.artifacts / f"b{batch}"))

    def _switch(self, batch: int) -> None:
        self.stop()  # two models at once may not fit in GPU memory
        self.driver = Driver(
            [sys.executable, "-m", "harness.backends.obelisk_driver",
             str(self.artifacts / f"b{batch}"), str(self.weights), self.launch],
            self.log_path, self.request_timeout_s, cwd=self.bench_root,
        )
        self.batch = batch
        reference = json.loads(self.golden_path.read_text())
        prompts = reference["prompts"][:batch]
        if len(prompts) < batch:
            raise RuntimeError(f"the golden file has {len(prompts)} prompts, batch {batch} needs more")
        got = self.driver.request(prompts, len(reference["tokens"][0]))
        self.checks[str(batch)] = golden.check(reference, got, self.check_margin)
        print(f"[obelisk/{self.launch}] B={batch} matches HuggingFace: {self.checks[str(batch)]}", flush=True)

    # ── generation ──────────────────────────────────────────────────────────
    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        if self.batch != len(prompts):
            self._switch(len(prompts))
        assert self.driver is not None
        t0 = time.perf_counter()
        self.driver.request(prompts, new_tokens)
        return GenResult(time.perf_counter() - t0, [len(p) for p in prompts])


class Driver(LineProcess):
    """A running `obelisk_driver.py`."""

    def request(self, prompts: list[list[int]], new_tokens: int) -> list[list[int]]:
        if len({len(p) for p in prompts}) != 1:
            raise RuntimeError("the sequences of a batch share one position, so prompts must be equally long")
        words = [new_tokens, *(t for p in prompts for t in p)]
        tokens = [int(t) for t in self.ask(" ".join(map(str, words)), "tokens").split()]
        if len(tokens) != new_tokens * len(prompts):
            raise RuntimeError(f"asked for {new_tokens} tokens x {len(prompts)}, got {len(tokens)}")
        return [tokens[i : i + new_tokens] for i in range(0, len(tokens), new_tokens)]
