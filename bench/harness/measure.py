"""The two passes that time an engine in one case. Both return raw samples only.

**Differential pass.** T(n) is the wall time in which an engine takes a batch of B fresh prompts
and generates n tokens for each: request overhead, prefill, first token and n - 1 decode steps.
Running n = 1 and n = N back to back and subtracting cancels everything but the decode steps:

    differential TPOT = (T(N) - T(1)) / (N - 1)

It times every engine the same way from the outside, including those that cannot stream.

**Latency pass.** The same batches again, now noting when each token arrives. Streaming costs an
engine some speed (a server serialises a message per token), so it never touches the samples of
the differential pass.

Each call gets freshly drawn random prompts, so prefix caches never hit and T(1) always includes a
real prefill. METRICS.md defines the metrics that `metrics.py` derives from the samples.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

from .config import Case, Workload
from .gpu import GpuMemorySampler


@dataclass(frozen=True)
class BatchTiming:
    """One batch, timed from the outside."""

    elapsed_s: float
    prompt_tokens: list[int]
    """Per sequence, as the engine counts them. May differ from the requested length by one."""


@dataclass
class RequestTrace:
    """What the client saw of one streamed request. Times count from the start of its batch."""

    sent_s: float
    arrivals_s: list[float] = field(default_factory=list)
    """When output arrived. One arrival may bring several tokens."""
    end_s: float | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


class Engine(ABC):
    """An engine under test: one model, any batch size of the workload."""

    vocab_size: int
    prompt_processing = "prefill"
    """How it reads a prompt, a key of `metrics.PROMPT_PROCESSING`."""
    streams = True
    """Whether `stream` works. If not, latencies come from the differential pass."""

    def describe(self) -> dict:
        """What to record with the results, read after the run."""
        return {}

    def start(self) -> None:
        """Does what is needed once, before any batch size."""

    def stop(self) -> None:
        """Frees the GPU. Must work in any state, also after a failure."""

    def prepare(self, batch: int) -> None:
        """Gets ready for one batch size. An engine that runs its own kernels loads the one for
        this size and raises if its tokens are wrong, so that no wrong answer is ever timed."""

    @abstractmethod
    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        """Generates exactly `new_tokens` greedy tokens for every prompt, as one batch."""

    def stream(self, prompts: list[list[int]], new_tokens: int) -> list[RequestTrace]:
        """As `generate`, noting the arrivals. A failed request has `error` set."""
        raise NotImplementedError


def measure_case(
    engine: Engine, case: Case, workload: Workload, rng: random.Random
) -> dict:
    """Runs both passes and returns the raw samples, ready for JSON. The engine must be prepared for
    the batch size."""

    def prompts() -> list[list[int]]:
        return random_prompts(rng, case.batch, case.prompt_len, engine.vocab_size)

    # Sampled while warming up, which runs the same calls as the timed repetitions but is discarded.
    with GpuMemorySampler() as memory:
        for _ in range(workload.warmup):
            engine.generate(prompts(), 1)
            engine.generate(prompts(), workload.decode_len)

    differential, prompt_tokens = [], []
    for _ in range(workload.repeats):
        # Both runs inside each repetition, so that clock and thermal drift hits both.
        short = engine.generate(prompts(), 1)
        full = engine.generate(prompts(), workload.decode_len)
        if full.elapsed_s <= short.elapsed_s:
            raise RuntimeError(
                f"{case}: T(1)={short.elapsed_s:.4f}s is not less than "
                f"T({workload.decode_len})={full.elapsed_s:.4f}s: "
                "the engine did not generate the requested tokens?"
            )
        differential.append({"t_short_s": short.elapsed_s, "t_full_s": full.elapsed_s})
        prompt_tokens += short.prompt_tokens + full.prompt_tokens

    traces = []
    if engine.streams and workload.latency_repeats:
        if workload.warmup:  # Once is enough: only the streaming path is still cold.
            engine.stream(prompts(), workload.decode_len)
        traces = [
            engine.stream(prompts(), workload.decode_len)
            for _ in range(workload.latency_repeats)
        ]

    return {
        "batch": case.batch,
        "prompt_len": case.prompt_len,
        "prompt_tokens_observed": {
            "min": min(prompt_tokens),
            "max": max(prompt_tokens),
        },
        "peak_gpu_memory_bytes": memory.peak_bytes if workload.warmup else None,
        "differential": differential,
        "traces": [
            [asdict(trace) for trace in batch_traces] for batch_traces in traces
        ],
    }


def random_prompts(
    rng: random.Random, batch: int, prompt_len: int, vocab_size: int
) -> list[list[int]]:
    """Prompts that no engine has seen, of valid and ordinary tokens."""
    # Stay clear of the low ids (bytes, control) and the high ids (special tokens).
    low, high = 1000, min(100_000, vocab_size - 1000)
    return [[rng.randrange(low, high) for _ in range(prompt_len)] for _ in range(batch)]
