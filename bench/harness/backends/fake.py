"""Simulated engine, so the full harness -> results -> report path runs on a laptop.

Returns a modelled elapsed time instead of sleeping:
    T(n) = prefill + n * (step + per_seq * B), with ~1% noise.
"""

from __future__ import annotations

import random

from ..protocol import GenResult


class Fake:
    OPTIONS = ("step_ms", "per_seq_ms", "prefill_ms")

    def __init__(self, step_ms: float = 2.0, per_seq_ms: float = 0.05, prefill_ms: float = 8.0):
        self.step_s, self.per_seq_s, self.prefill_s = step_ms / 1e3, per_seq_ms / 1e3, prefill_ms / 1e3
        self.vocab_size = 32_000
        self._rng = random.Random(0)

    def describe(self) -> dict:
        return {"simulated": True}

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        b = len(prompts)
        t = self.prefill_s + new_tokens * (self.step_s + self.per_seq_s * b)
        return GenResult(t * self._rng.uniform(0.99, 1.01), [len(p) for p in prompts])
