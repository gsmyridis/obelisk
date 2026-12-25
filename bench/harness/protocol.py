"""Measurement protocol: differential time-per-output-token (TPOT).

T(n) is the wall time for an engine to take a batch of B fresh prompts and generate n
tokens for each: request overhead + prefill + first token + (n - 1) decode steps.
Running n = 1 and n = N back to back and subtracting cancels everything except the
decode steps:

    TPOT = (T(N) - T(1)) / (N - 1)

Why this instead of streaming inter-token latency: servers coalesce streamed tokens into
chunks, and in-process backends (torch, megakernels) have no stream at all. The
difference method measures every backend the same way from the outside.

Each call gets freshly drawn random prompts, so prefix caches (vLLM APC, SGLang radix
cache, MAX prefix cache) never hit and T(1) always includes a real prefill.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenResult:
    elapsed_s: float
    prompt_tokens: list[int]  # as counted by the engine (may differ from requested by +-1)


class Generator(Protocol):
    vocab_size: int

    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        """Generate exactly `new_tokens` greedy tokens for every prompt, as one batch."""
        ...


def make_prompts(rng: random.Random, batch: int, prompt_len: int, vocab_size: int) -> list[list[int]]:
    # Stay clear of the low ids (bytes, control) and the high ids (special tokens).
    lo, hi = 1000, min(100_000, vocab_size - 1000)
    return [[rng.randrange(lo, hi) for _ in range(prompt_len)] for _ in range(batch)]


def measure(
    gen: Generator,
    *,
    batch: int,
    prompt_len: int,
    decode_len: int,
    warmup: int,
    repeats: int,
    rng: random.Random,
) -> dict:
    """Measure TPOT at one batch size. Warmup repetitions run the same calls and are dropped."""
    samples = []
    observed_prompt_tokens: list[int] = []
    for i in range(warmup + repeats):
        # Alternate the two runs inside each repetition so clock/thermal drift hits both.
        short = gen.generate(make_prompts(rng, batch, prompt_len, gen.vocab_size), 1)
        full = gen.generate(make_prompts(rng, batch, prompt_len, gen.vocab_size), decode_len)
        if i < warmup:
            continue
        tpot = (full.elapsed_s - short.elapsed_s) / (decode_len - 1)
        if tpot <= 0:
            raise RuntimeError(
                f"non-positive TPOT at batch {batch}: T(1)={short.elapsed_s:.4f}s "
                f"T({decode_len})={full.elapsed_s:.4f}s — engine did not generate the requested tokens?"
            )
        samples.append({"t_short_s": short.elapsed_s, "t_full_s": full.elapsed_s, "tpot_s": tpot})
        observed_prompt_tokens += short.prompt_tokens + full.prompt_tokens

    tpots = [s["tpot_s"] for s in samples]
    median = statistics.median(tpots)
    return {
        "batch": batch,
        "tpot_s": {"median": median, "min": min(tpots), "max": max(tpots)},
        "decode_tok_per_s": batch / median,
        "t_short_s_median": statistics.median(s["t_short_s"] for s in samples),
        "prompt_tokens_observed": {
            "min": min(observed_prompt_tokens),
            "max": max(observed_prompt_tokens),
        },
        "samples": samples,
    }
