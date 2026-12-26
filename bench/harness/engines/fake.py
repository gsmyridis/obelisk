"""A simulated engine, so that the full path from workload to report runs on a laptop.

It returns modelled times instead of sleeping, with about 1% of noise:

    T(n) = prefill + n * (step + per_sequence * B)
"""

from __future__ import annotations

import random

from ..config import FakeOptions
from ..measure import BatchTiming, Engine, RequestTrace


class FakeEngine(Engine):
    """An engine that computes its times from `FakeOptions`."""

    vocab_size = 32_000

    def __init__(self, options: FakeOptions) -> None:
        self._options = options
        self._rng = random.Random(0)

    def describe(self) -> dict:
        return {"note": "simulated"}

    def _token_times(self, batch: int, new_tokens: int) -> list[float]:
        step_ms = self._options.step_ms + self._options.per_sequence_ms * batch
        scale = self._rng.uniform(0.99, 1.01) / 1e3
        return [
            (self._options.prefill_ms + (i + 1) * step_ms) * scale
            for i in range(new_tokens)
        ]

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        return BatchTiming(
            self._token_times(len(prompts), new_tokens)[-1], [len(p) for p in prompts]
        )

    def stream(self, prompts: list[list[int]], new_tokens: int) -> list[RequestTrace]:
        times = self._token_times(len(prompts), new_tokens)
        return [
            RequestTrace(0.0, times, times[-1], len(p), new_tokens) for p in prompts
        ]
