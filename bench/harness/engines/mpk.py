"""MPK (Mirage Persistent Kernel), driven through its own Hopper demo for Qwen3.

The demo fixes the batch when it builds the graph, so every batch size has its own kernel.

MPK admits requests while they fit in `max_num_batched_tokens`, so the prompts of a batch are not
read together: the sequences would run at different positions, and part of the run at less than
the full batch. A timed request therefore has a one-token prompt, and the rest of the prompt
length is decoded as well. All sequences then move in step, T(n) covers the same cache lengths as
in the other engines, and the difference of two runs is n - 1 full steps. Correctness is checked
on the full reference prompts.

The whole decode loop runs on the GPU, which reports nothing before it ends: MPK cannot stream. For
the same reason it cannot be given the tokens of a sequence one by one, so the check compares what
it generates freely.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from transformers import AutoConfig

from .. import reference_tokens
from ..config import BENCH_DIR, MpkOptions
from ..driver_process import DriverProcess
from ..measure import BatchTiming
from .checked import CheckedEngine

CUDA = "/usr/local/cuda"


class MpkEngine(CheckedEngine[DriverProcess]):
    """MPK's demo, with a driver process per batch size."""

    prompt_processing = "one_token"
    streams = False

    def __init__(
        self, options: MpkOptions, model: str, env: str, log_path: Path
    ) -> None:
        super().__init__(model)
        self._options = options
        self._source = BENCH_DIR / "envs" / env / "src" / "mirage"
        self._log_path = log_path
        self.vocab_size = AutoConfig.from_pretrained(model).vocab_size

    def describe(self) -> dict:
        return {
            **super().describe(),
            "demo": self._options.demo,
            "demo_flags": self._options.demo_flags,
            "batched_tokens": self._options.batched_tokens,
            "max_seq_length": self._options.max_seq_length,
            "note": "one-line fix to its Hopper code generator (see harness/engines/build_mpk.sh)",
        }

    def start(self) -> None:
        if not (self._source / self._options.demo).exists():
            raise RuntimeError(f"no MPK checkout at {self._source}")

    def launch_driver(self, batch: int) -> DriverProcess:
        options, demo = self._options, self._source / self._options.demo
        return DriverProcess(
            [
                *(
                    sys.executable,
                    str(Path(__file__).with_name("mpk_driver.py")),
                    demo.name,
                ),
                *("--use-mirage", "--ignore-eos", "--model", self.model),
                *("--max-num-batched-requests", str(batch)),
                *("--max-num-batched-tokens", str(options.batched_tokens[str(batch)])),
                *("--max-seq-length", str(options.max_seq_length), *options.demo_flags),
            ],
            self._log_path,
            options.request_timeout_s,
            cwd=demo.parent,
            env={
                "MIRAGE_HOME": str(self._source),
                # MPK runs nvcc when it builds the graph, and ssh sessions lack the
                # settings of the image.
                "PATH": f"{CUDA}/bin{os.pathsep}{os.environ['PATH']}",
                "LIBRARY_PATH": f"{CUDA}/lib64/stubs",
            },
        )

    def compare(self, driver: DriverProcess, reference: dict, batch: int) -> dict:
        prompts = reference["prompts"][:batch]
        length = len(prompts[0]) + len(reference["tokens"][0])
        got = _run(driver, prompts, length)["tokens"]
        return reference_tokens.check_generated(
            reference, got, self._options.check_margin
        )

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        answer = _run(
            self.driver(len(prompts)),
            [p[:1] for p in prompts],
            len(prompts[0]) + new_tokens,
        )
        return BatchTiming(answer["elapsed_s"], [1] * len(prompts))


def _run(driver: DriverProcess, prompts: list[list[int]], length: int) -> dict:
    """Decodes every prompt until the sequence, prompt included, has `length` tokens."""
    return json.loads(
        driver.ask(json.dumps({"prompts": prompts, "max_seq_length": length}), "result")
    )
