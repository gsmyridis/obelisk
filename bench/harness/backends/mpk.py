"""MPK (Mirage Persistent Kernel), driven through its own Hopper demo for Qwen3.

Every batch size is a separate kernel in a separate process, because the demo fixes the
batch when it builds the graph.

MPK admits requests while they fit in `max_num_batched_tokens`, so the prompts of a batch
are not read together: the sequences would run at different positions, and part of the run
at less than the full batch. A timed request therefore has a one-token prompt, and the rest
of the prompt is decoded as well. All sequences then move in step, T(n) covers the same
cache lengths as in the other engines, and the difference of two runs is n - 1 full steps.
Correctness is checked on the full reference prompts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .. import golden
from ..protocol import GenResult
from ..subproc import LineProcess

CUDA = "/usr/local/cuda"


class MPK:
    NOTE = (
        "timed with one-token prompts, decoding up to the same lengths (see harness/backends/mpk.py); "
        "one-line fix to its Hopper code generator (see remote/setup_mpk.sh)"
    )

    def __init__(
        self,
        *,
        model: str,
        demo: str,
        demo_flags: list[str],
        batched_tokens: dict[str, int],
        max_seq_length: int,
        check_margin: float,
        request_timeout_s: float,
        bench_root: Path,
        env: str,
        log_path: Path,
    ):
        from transformers import AutoConfig

        self.model = model
        self.source = bench_root / "envs" / env / "src" / "mirage"
        self.demo = demo
        self.demo_flags = demo_flags
        self.batched_tokens = batched_tokens
        self.max_seq_length = max_seq_length
        self.check_margin = check_margin
        self.request_timeout_s = request_timeout_s
        self.golden_path = bench_root / "golden" / f"{model.replace('/', '--')}.json"
        self.vocab_size = AutoConfig.from_pretrained(model).vocab_size
        self.log_path = log_path
        self.checks: dict[str, dict] = {}
        self.driver: LineProcess | None = None
        self.batch: int | None = None

    def describe(self) -> dict:
        return {
            "demo": self.demo,
            "demo_flags": self.demo_flags,
            "batched_tokens": self.batched_tokens,
            "max_seq_length": self.max_seq_length,
            "note": self.NOTE,
            "matches_huggingface": self.checks,
        }

    def start(self) -> None:
        if not (self.source / self.demo).exists():
            raise RuntimeError(f"no MPK checkout at {self.source}")

    def stop(self) -> None:
        if self.driver is not None:
            self.driver.stop()
        self.driver, self.batch = None, None

    def _switch(self, batch: int) -> None:
        self.stop()  # two models at once may not fit in GPU memory
        demo = self.source / self.demo
        self.driver = LineProcess(
            [sys.executable, str(Path(__file__).with_name("mpk_driver.py")), demo.name,
             "--use-mirage", "--ignore-eos", "--model", self.model,
             "--max-num-batched-requests", str(batch),
             "--max-num-batched-tokens", str(self.batched_tokens[str(batch)]),
             "--max-seq-length", str(self.max_seq_length), *self.demo_flags],
            self.log_path, self.request_timeout_s, cwd=demo.parent,
            env={
                "MIRAGE_HOME": str(self.source),
                # MPK runs nvcc when it builds the graph; ssh sessions lack the image's own settings.
                "PATH": f"{CUDA}/bin{os.pathsep}{os.environ['PATH']}",
                "LIBRARY_PATH": f"{CUDA}/lib64/stubs",
            },
        )
        self.batch = batch
        reference = json.loads(self.golden_path.read_text())
        prompts = reference["prompts"][:batch]
        if len(prompts) < batch:
            raise RuntimeError(f"the golden file has {len(prompts)} prompts, batch {batch} needs more")
        got = self._run(prompts, len(prompts[0]) + len(reference["tokens"][0]))["tokens"]
        self.checks[str(batch)] = golden.check(reference, got, self.check_margin)
        print(f"[mpk] B={batch} matches HuggingFace: {self.checks[str(batch)]}", flush=True)

    def _run(self, prompts: list[list[int]], end: int) -> dict:
        assert self.driver is not None
        return json.loads(self.driver.ask(json.dumps({"prompts": prompts, "max_seq_length": end}), "result"))

    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        if self.batch != len(prompts):
            self._switch(len(prompts))
        elapsed = self._run([p[:1] for p in prompts], len(prompts[0]) + new_tokens)["elapsed_s"]
        return GenResult(elapsed, [1] * len(prompts))
