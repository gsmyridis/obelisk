"""Raw samples -> metrics. Pure functions; METRICS.md holds the definitions and the reasons."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from .measure import RequestTrace, is_stable

SAME_ARRIVAL_S = 1e-4
"""Output that arrives closer together than this left the engine together: the network stack split
it. The roofline of the smallest model here is ten times longer, so no decode step is this short."""

PROMPT_PROCESSING = {
    "prefill": None,
    "token_by_token": "no prefill graph, the prompt is decoded token by token first",
    "one_token": "timed with one-token prompts, the rest of the prompt length is decoded as output",
}
"""How an engine reads its prompt, and why that makes its TTFT, end-to-end latency and batch
throughput another quantity than those of an engine with a real prefill."""


# =======================================================================
# DISTRIBUTIONS
# =======================================================================


@dataclass(frozen=True)
class Distribution:
    """Statistics of one metric. Those that the samples cannot support are None."""

    count: int
    mean: float
    std: float | None
    min: float
    p50: float
    p90: float | None
    p95: float | None
    p99: float | None
    max: float


def distribution(samples: Sequence[float]) -> Distribution | None:
    """None without samples, so that "not measured" is never mistaken for a number."""
    if not samples:
        return None
    ordered = sorted(samples)
    return Distribution(
        count=len(ordered),
        mean=statistics.fmean(ordered),
        std=statistics.stdev(ordered) if len(ordered) > 1 else None,
        min=ordered[0],
        p50=statistics.median(ordered),
        p90=_tail_percentile(ordered, 90),
        p95=_tail_percentile(ordered, 95),
        p99=_tail_percentile(ordered, 99),
        max=ordered[-1],
    )


def _tail_percentile(ordered: list[float], percent: int) -> float | None:
    """Linear interpolation between the closest ranks, or None if fewer than one sample is
    expected above the percentile: it would then restate the maximum."""
    if len(ordered) * (100 - percent) < 100:
        return None
    rank = (len(ordered) - 1) * percent / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


# =======================================================================
# ONE REQUEST
# =======================================================================


@dataclass(frozen=True)
class RequestMetrics:
    """The latencies of one successful request."""

    ttft_s: float
    end_to_end_s: float
    tpot_s: float | None
    itl_s: list[float]
    tokens_per_arrival: float


def failure(trace: RequestTrace, expected_tokens: int) -> str | None:
    """Why a request does not count as successful, or None if it does."""
    if trace.error is not None:
        return trace.error
    if trace.output_tokens != expected_tokens:
        return f"asked for {expected_tokens} tokens, got {trace.output_tokens}"
    if not trace.arrivals_s or trace.end_s is None:
        return "no output arrived"
    return None


def request_metrics(trace: RequestTrace) -> RequestMetrics:
    """The metrics of a request for which `failure` is None."""
    assert trace.end_s is not None
    arrivals = [trace.arrivals_s[0]]
    for t in trace.arrivals_s[1:]:
        if t - arrivals[-1] >= SAME_ARRIVAL_S:
            arrivals.append(t)
    decode_s = arrivals[-1] - arrivals[0]
    return RequestMetrics(
        ttft_s=arrivals[0] - trace.sent_s,
        end_to_end_s=trace.end_s - trace.sent_s,
        # With a single arrival there is no decode phase to observe, however many tokens it held.
        tpot_s=decode_s / (trace.output_tokens - 1) if decode_s > 0 else None,
        itl_s=[b - a for a, b in pairwise(arrivals)],
        tokens_per_arrival=trace.output_tokens / len(arrivals),
    )


# =======================================================================
# ONE CASE
# =======================================================================


@dataclass(frozen=True)
class CaseMetrics:
    """Everything reported about one engine in one case."""

    batch: int
    prompt_len: int
    differential_tpot_s: Distribution
    decode_tok_per_s: float
    roofline_fraction: float | None
    latency_source: str
    ttft_s: Distribution | None
    itl_s: Distribution | None
    tpot_s: Distribution | None
    end_to_end_s: Distribution | None
    sequence_tok_per_s: Distribution | None
    batch_tok_per_s: Distribution | None
    total_tok_per_s: Distribution | None
    requests_per_s: Distribution | None
    tokens_per_arrival: float | None
    requests: int
    failed_requests: int
    incomplete_batches: int
    failure_reasons: list[str]
    peak_gpu_memory_bytes: int | None
    sm_clock_mhz: float | None
    memory_clock_mhz: float | None
    power_w: float | None
    throttled_fraction: dict[str, float] | None
    """By reason. Several reasons can hold at once, so the fractions do not add up."""
    unstable_warmups: int


def case_metrics(
    point: dict, decode_len: int, roofline_tpot_s: float | None
) -> CaseMetrics:
    """Derives the metrics of one case from what `measure.measure_case` returned."""
    batch, runs = point["batch"], point["differential"]
    tpot = distribution(
        [differential_tpot(r["t_short_s"], r["t_full_s"], decode_len) for r in runs]
    )
    assert tpot is not None, "a case is recorded only with at least one repetition"

    traces = [
        [RequestTrace(**trace) for trace in batch_traces]
        for batch_traces in point["traces"]
    ]
    reasons = [
        [failure(t, decode_len) for t in batch_traces] for batch_traces in traces
    ]
    # Once a request fails, the others of its batch run in a smaller one: none of them counts.
    complete = [b for b, why in zip(traces, reasons, strict=True) if not any(why)]
    requests = [request_metrics(t) for b in complete for t in b]
    tpots = [r.tpot_s for r in requests if r.tpot_s is not None]

    if traces:
        source = "stream"
        ttft, end_to_end = (
            [r.ttft_s for r in requests],
            [r.end_to_end_s for r in requests],
        )
        walls = [
            max(t.end_s or 0.0 for t in b) - min(t.sent_s for t in b) for b in complete
        ]
        inputs = [sum(t.prompt_tokens for t in b) for b in complete]
    else:
        # The batch is one request to an engine that does not stream. Its first token is available
        # when a request for one token returns.
        source = "whole batch"
        ttft, end_to_end = [r["t_short_s"] for r in runs], [r["t_full_s"] for r in runs]
        # Files from before 29 December 2026 have no mean. Their prompts had one length.
        observed = point["prompt_tokens_observed"]
        inputs = [batch * observed.get("mean", observed["max"])] * len(runs)
        walls = end_to_end

    failed = [why for batch_reasons in reasons for why in batch_reasons if why]
    return CaseMetrics(
        batch=batch,
        prompt_len=point["prompt_len"],
        differential_tpot_s=tpot,
        decode_tok_per_s=batch / tpot.p50,
        roofline_fraction=roofline_tpot_s / tpot.p50 if roofline_tpot_s else None,
        latency_source=source,
        ttft_s=distribution(ttft),
        itl_s=distribution([gap for r in requests for gap in r.itl_s]),
        tpot_s=distribution(tpots),
        end_to_end_s=distribution(end_to_end),
        sequence_tok_per_s=distribution([1 / t for t in tpots]),
        batch_tok_per_s=distribution([batch * decode_len / w for w in walls]),
        total_tok_per_s=distribution(
            [(batch * decode_len + i) / w for w, i in zip(walls, inputs, strict=True)]
        ),
        requests_per_s=distribution([batch / w for w in walls]),
        tokens_per_arrival=statistics.fmean(r.tokens_per_arrival for r in requests)
        if requests
        else None,
        requests=sum(len(b) for b in traces),
        failed_requests=len(failed),
        incomplete_batches=len(traces) - len(complete),
        failure_reasons=sorted(set(failed)),
        peak_gpu_memory_bytes=point["peak_gpu_memory_bytes"],
        **_condition_metrics(point.get("conditions", [])),
    )


def _condition_metrics(conditions: list[dict]) -> dict:
    """What the GPU did during a case, from one entry per round. Older files have none."""
    samples = [s for c in conditions for s in c["gpu_samples"]]

    def median(key: str) -> float | None:
        values = [s[key] for s in samples if s[key] is not None]
        return statistics.median(values) if values else None

    throttled = [c["throttled_us"] for c in conditions]
    fractions = None
    if throttled and all(throttled):
        timed_us = sum(c["timed_s"] for c in conditions) * 1e6
        fractions = {r: sum(t[r] for t in throttled) / timed_us for r in throttled[0]}
    warmups = [c["warmup_s"] for c in conditions if c["warmup_s"]]
    return {
        "sm_clock_mhz": median("sm_clock_mhz"),
        "memory_clock_mhz": median("memory_clock_mhz"),
        "power_w": median("power_w"),
        "throttled_fraction": fractions,
        "unstable_warmups": sum(not is_stable(w) for w in warmups),
    }


def differential_tpot(t_short_s: float, t_full_s: float, decode_len: int) -> float:
    """`(T(N) - T(1)) / (N - 1)`: see `measure.py`."""
    return (t_full_s - t_short_s) / (decode_len - 1)


# =======================================================================
# COMPARISON OF TWO ENGINES
# =======================================================================

_T_95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)
"""The 97.5% quantile of Student's t distribution for 1 to 9 degrees of freedom. More rounds use the
last one, which makes the interval slightly too wide."""


@dataclass(frozen=True)
class Ratio:
    """The time per token of an engine over that of another, with its 95% confidence interval."""

    mean: float
    low: float | None
    high: float | None
    """None with fewer than two rounds: repetitions in one process do not show how much a new start
    changes the result."""
    rounds: int

    @property
    def is_significant(self) -> bool:
        """Whether the interval excludes equal speed."""
        if self.low is None or self.high is None:
            return False
        return not self.low <= 1.0 <= self.high


def tpot_ratio(tpots: Sequence[float], baseline: Sequence[float]) -> Ratio:
    """Compares two engines by their median differential TPOT in the same rounds.

    The ratio is taken in each round, so what the engines share in it, such as the temperature of
    the GPU, cancels. The mean is the geometric one, for which A over B is the inverse of B over A.
    """
    logs = [math.log(a / b) for a, b in zip(tpots, baseline, strict=True)]
    mean = statistics.fmean(logs)
    if len(logs) < 2:
        return Ratio(math.exp(mean), None, None, len(logs))
    t = _T_95[min(len(logs) - 1, len(_T_95)) - 1]
    margin = t * statistics.stdev(logs) / math.sqrt(len(logs))
    return Ratio(
        math.exp(mean), math.exp(mean - margin), math.exp(mean + margin), len(logs)
    )
