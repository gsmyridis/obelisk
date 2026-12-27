"""The first-generation MegaKittens (HazyResearch/Megakernels), through its Llama demo for Hopper.

The kernels of the demo are written for the shapes of Llama 3.2 1B and for a single sequence, so
nothing else can be run. The successor, branch `mk-v2`, compiles more graphs, but only for
Blackwell.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from transformers import AutoConfig

from .. import reference_tokens
from ..config import BENCH_DIR, MegakittensOptions, Workload
from ..driver_process import DriverProcess
from ..measure import BatchTiming
from .checked import CheckedEngine


class MegakittensEngine(CheckedEngine[DriverProcess]):
    """The Llama demo of MegaKittens. It launches its megakernel once per token."""

    streams = False

    def __init__(
        self,
        options: MegakittensOptions,
        model: str,
        workload: Workload,
        env: str,
        log_path: Path,
    ) -> None:
        super().__init__(model)
        self._options = options
        self._source = BENCH_DIR / "envs" / env / "src" / "megakernels"
        self._max_length = workload.max_model_len
        self._log_path = log_path
        self.vocab_size = AutoConfig.from_pretrained(model).vocab_size

    def launch_driver(self, batch: int) -> DriverProcess:
        driver = Path(__file__).with_name("megakittens_driver.py")
        return DriverProcess(
            [
                *(sys.executable, str(driver)),
                *(str(self._source), self.model, str(self._max_length)),
            ],
            self._log_path,
            self._options.request_timeout_s,
        )

    def compare(self, driver: DriverProcess, reference: dict, batch: int) -> dict:
        new_tokens = len(reference["tokens"][0])
        got = [_run(driver, p, new_tokens)["tokens"] for p in reference["prompts"]]
        return reference_tokens.check_generated(
            reference, got, self._options.check_margin
        )

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        (prompt,) = prompts
        answer = _run(self.driver(1), prompt, new_tokens)
        return BatchTiming(answer["elapsed_s"], [len(prompt)])


def _run(driver: DriverProcess, prompt: list[int], new_tokens: int) -> dict:
    request = {"prompt": prompt, "new_tokens": new_tokens}
    return json.loads(driver.ask(json.dumps(request), "result"))
