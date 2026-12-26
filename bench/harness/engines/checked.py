"""What Obelisk and MPK share: a kernel per batch size, checked before it is timed.

Both compile a separate kernel for every batch size and run it in a driver process of its own. A
fast wrong answer is not a result, so a new driver must first reproduce the greedy tokens of
eager HuggingFace. Until it has, `driver` refuses to hand it out, so it cannot be timed.
"""

from __future__ import annotations

import json
from abc import abstractmethod

from .. import reference_tokens
from ..driver_process import DriverProcess
from ..measure import Engine
from ..status import status


class CheckedEngine[Driver: DriverProcess](Engine):
    """An engine that runs its own kernels, one per batch size."""

    def __init__(self, model: str, check_margin: float) -> None:
        self.model = model
        self._check_margin = check_margin
        self._checks: dict[str, dict] = {}
        self._driver: Driver | None = None
        self._checked_batch: int | None = None

    @abstractmethod
    def launch_driver(self, batch: int) -> Driver:
        """Starts the kernel for one batch size."""

    @abstractmethod
    def decode(
        self, driver: Driver, prompts: list[list[int]], new_tokens: int
    ) -> list[list[int]]:
        """The greedy tokens of each prompt."""

    def describe(self) -> dict:
        return {"matches_huggingface": self._checks}

    def stop(self) -> None:
        self._checked_batch = None
        if self._driver is not None:
            self._driver.stop()
            self._driver = None

    def prepare(self, batch: int) -> None:
        self.stop()  # two models at once may not fit in GPU memory
        self._driver = self.launch_driver(batch)
        reference = json.loads(reference_tokens.reference_path(self.model).read_text())
        prompts = reference["prompts"][:batch]
        if len(prompts) < batch:
            raise RuntimeError(
                f"there are reference tokens for {len(prompts)} prompts, batch {batch} needs more"
            )
        got = self.decode(self._driver, prompts, len(reference["tokens"][0]))
        self._checks[str(batch)] = reference_tokens.check(
            reference, got, self._check_margin
        )
        self._checked_batch = batch
        print(f"B={batch} matches HuggingFace: {self._checks[str(batch)]}", flush=True)
        compared = self._checks[str(batch)]["tokens_compared"]
        status(f"B={batch}: the output matches HuggingFace for {compared} tokens")

    def driver(self, batch: int) -> Driver:
        """The running kernel for this batch size, which has passed the check."""
        if self._driver is None or self._checked_batch != batch:
            raise RuntimeError(
                f"no kernel for batch {batch} has passed the correctness check"
            )
        return self._driver
