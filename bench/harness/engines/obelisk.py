"""Obelisk: a megakernel per batch size.

`machine/compile_megakernels.py` writes the Mojo on the laptop. Here it is built, given the
checkpoint's weights, checked against HuggingFace's tokens, and only then timed.

The graph decodes one position per run and there is no prefill graph yet, so a prompt is fed token
by token. That makes T(1) and the time to first token long. It cancels in the differential TPOT.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, islice
from pathlib import Path

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession
from obelisk.timeline import Timeline

from .. import reference_tokens
from ..config import BENCH_DIR, ObeliskOptions, Workload, slug
from ..driver_process import DriverProcess
from ..measure import BatchTiming, RequestTrace
from ..roofline import find_snapshot
from ..status import status
from . import obelisk_weights
from .checked import CheckedEngine


class ObeliskDriver(DriverProcess):
    """A running `obelisk_driver.py`."""

    def predict(self, sequences: list[list[int]]) -> list[list[int]]:
        """The next token after every position of each sequence."""
        answer = self.ask(f"predict {_words(sequences)}", "tokens")
        tokens = iter(int(t) for t in answer.split())
        return [list(islice(tokens, len(sequence))) for sequence in sequences]

    def decode(self, prompts: list[list[int]], new_tokens: int) -> list[list[int]]:
        answer = self.ask(f"{new_tokens} {_words(prompts)}", "tokens")
        tokens = [int(t) for t in answer.split()]
        if len(tokens) != new_tokens * len(prompts):
            raise RuntimeError(
                f"asked for {new_tokens} tokens x {len(prompts)}, got {len(tokens)}"
            )
        return [tokens[i : i + new_tokens] for i in range(0, len(tokens), new_tokens)]

    def token_times(self) -> list[float]:
        """When each token of the last request was ready, in seconds after the driver read it."""
        return [float(t) for t in self.ask("times", "times").split()]

    def timeline(self, path: Path) -> Timeline:
        """That of the last decode step, which is also written to `path`."""
        self.ask(f"timeline {path}", "timeline")
        return Timeline.load(path)


def _words(sequences: list[list[int]]) -> str:
    """Sequences as the driver reads them: all lengths, then all tokens."""
    lengths = [len(sequence) for sequence in sequences]
    return " ".join(map(str, [*lengths, *chain.from_iterable(sequences)]))


class ObeliskEngine(CheckedEngine[ObeliskDriver]):
    """Obelisk's megakernels, with a driver process per batch size."""

    prompt_processing = "token_by_token"

    def __init__(
        self, options: ObeliskOptions, model: str, workload: Workload, log_path: Path
    ) -> None:
        super().__init__(model)
        self._options = options
        self._workload = workload
        self._artifacts = BENCH_DIR / "artifacts" / slug(model)
        self._weights = BENCH_DIR / "weights" / slug(model)
        self._log_path = log_path
        self._build_s: float | None = None
        self._manifest = json.loads((self._artifacts / "manifest.json").read_text())
        self.vocab_size = self._manifest["config"]["vocab_size"]
        if self._manifest["max_seq_len"] < workload.max_model_len:
            raise RuntimeError(
                "the megakernel was compiled for a shorter context than max_model_len"
            )

    def describe(self) -> dict:
        return {
            **super().describe(),
            "launch": self._options.launch,
            "compiler_revision": self._manifest["compiler_revision"],
            "kernels": self._manifest["kernels"],
            "mojo_build_s": self._build_s,
        }

    def start(self) -> None:
        # All in one pool, because the tests would build theirs one after another. They find them in
        # the cache of `InferenceSession`.
        status("building the megakernels and the small graphs with mojo")
        tests = self._artifacts.parent / "tests"
        artifacts = [
            *(
                self._artifacts / self._options.artifact(b)
                for b in self._workload.batch_sizes
            ),
            *(path.parent for path in sorted(tests.glob("*/manifest.json"))),
        ]
        started = time.monotonic()
        with ThreadPoolExecutor() as pool:
            list(pool.map(self._build, artifacts))
        self._build_s = time.monotonic() - started
        status("testing small graphs")
        self._test_small_graphs()
        snapshot = find_snapshot(self.model)
        if snapshot is None:
            raise RuntimeError(f"no checkpoint of {self.model}")
        obelisk_weights.convert(self._manifest, snapshot, self._weights)

    def _test_small_graphs(self) -> None:
        """Runs small graphs first: they show in seconds which part of a megakernel is broken."""
        done = subprocess.run(
            [sys.executable, "-m", "unittest", "obelisk.tests.test_megakernels"],
            cwd=BENCH_DIR,
            env={
                **os.environ,
                "OBELISK_ARTIFACTS": str(self._artifacts.parent / "tests"),
            },
            check=False,
            capture_output=True,
            text=True,
            timeout=self._options.request_timeout_s,
        )
        print(done.stdout + done.stderr, flush=True)
        if done.returncode != 0:
            raise RuntimeError("the megakernel tests failed")

    def _build(self, artifact: Path) -> None:
        """Fills the session's cache, from which the driver and the tests load megakernels."""
        InferenceSession().compile(EmittedMojo.load(artifact))

    def launch_driver(self, batch: int) -> ObeliskDriver:
        module, artifact = (
            "harness.engines.obelisk_driver",
            self._artifacts / self._options.artifact(batch),
        )
        return ObeliskDriver(
            [
                sys.executable,
                "-m",
                module,
                str(artifact),
                str(self._weights),
                self._options.launch,
            ],
            self._log_path,
            self._options.request_timeout_s,
            cwd=BENCH_DIR,
        )

    def compare(self, driver: ObeliskDriver, reference: dict, batch: int) -> dict:
        # Every position that the timed runs reach, and with sequences as uneven as theirs.
        w = self._workload
        lengths = [
            length + w.decode_len
            for length in w.prompt_lengths(batch, max(w.prompt_lens))
        ]
        given = [
            sequence[:length]
            for sequence, length in zip(
                reference["sequences"][:batch], lengths, strict=True
            )
        ]
        predicted = driver.predict(given)
        # Written before the check, which only names the first wrong token: this shows how many
        # there are and where, without another run.
        name = f"{self._log_path.name.removesuffix('.driver.log')}-b{batch}.json"
        self._log_path.with_name(name).write_text(json.dumps(predicted))
        return reference_tokens.check_predictions(
            reference, predicted, self._options.check_margin
        )

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        driver = self.driver(len(prompts))
        started = time.perf_counter()
        driver.decode(prompts, new_tokens)
        elapsed = time.perf_counter() - started
        if self._options.profile and new_tokens > 1:
            average = sum(map(len, prompts)) // len(prompts)
            self._write_timeline(driver, len(prompts), average)
        return BatchTiming(elapsed, [len(p) for p in prompts])

    def _write_timeline(
        self, driver: ObeliskDriver, batch: int, prompt_len: int
    ) -> None:
        """Writes the last step of a case to the run directory, over that of an earlier
        repetition: the raw records, a trace for Perfetto, and a summary."""
        run_dir = self._log_path.parent.parent
        name = (
            f"{self._log_path.name.removesuffix('.driver.log')}-b{batch}-p{prompt_len}"
        )
        stem = run_dir / "timelines" / name
        stem.parent.mkdir(exist_ok=True)
        timeline = driver.timeline(stem.with_name(f"{name}.npz"))
        timeline.write_trace(stem.with_name(f"{name}.json.gz"))
        gpu = json.loads((run_dir / "system.json").read_text())["gpu"]
        summary = timeline.summary(gpu and gpu["peak_hbm_bw"])
        stem.with_name(f"{name}.txt").write_text(summary + "\n")

    def stream(self, prompts: list[list[int]], new_tokens: int) -> list[RequestTrace]:
        driver = self.driver(len(prompts))
        driver.decode(prompts, new_tokens)
        times = driver.token_times()
        return [
            RequestTrace(0.0, times, times[-1], len(p), new_tokens) for p in prompts
        ]
