"""The edge cases that METRICS.md defines: where a metric must be None, and what does not count."""

import math
import unittest

from harness.measure import RequestTrace
from harness.metrics import (
    case_metrics,
    distribution,
    failure,
    request_metrics,
    tpot_ratio,
)


def trace(arrivals: list[float], tokens: int, **changes) -> dict:
    fields = {
        "sent_s": 0.0,
        "arrivals_s": arrivals,
        "end_s": arrivals[-1] if arrivals else 1.0,
    }
    return {
        **fields,
        "prompt_tokens": 8,
        "output_tokens": tokens,
        "error": None,
        **changes,
    }


def point(*batches: list[dict], batch: int = 2) -> dict:
    return {
        "batch": batch,
        "prompt_len": 8,
        "prompt_tokens_observed": {"min": 8, "max": 8},
        "peak_gpu_memory_bytes": None,
        "differential": [{"t_short_s": 1.0, "t_full_s": 3.0}],
        "traces": list(batches),
    }


class DistributionTests(unittest.TestCase):
    def test_no_samples_is_none(self) -> None:
        self.assertIsNone(distribution([]))

    def test_a_statistic_needs_enough_samples(self) -> None:
        """A p99 of 20 samples would be the maximum under another name."""
        for count, supported in (
            (1, ""),
            (2, "std"),
            (9, "std"),
            (10, "std p90"),
            (20, "std p90 p95"),
            (99, "std p90 p95"),
        ):
            with self.subTest(count=count):
                d = distribution([float(i) for i in range(count)])
                got = [
                    name
                    for name in ("std", "p90", "p95", "p99")
                    if getattr(d, name) is not None
                ]
                self.assertEqual(got, supported.split())

    def test_percentiles_interpolate(self) -> None:
        d = distribution([float(i) for i in range(101)][::-1])
        self.assertEqual((d.p50, d.p90, d.p95, d.p99), (50, 90, 95, 99))
        self.assertAlmostEqual(distribution([float(i) for i in range(10)]).p90, 8.1)


class RequestTests(unittest.TestCase):
    def test_one_output_token_has_no_decode_phase(self) -> None:
        m = request_metrics(RequestTrace(**trace([0.5], 1, sent_s=0.1)))
        self.assertAlmostEqual(m.ttft_s, 0.4)
        self.assertEqual((m.tpot_s, m.itl_s), (None, []))

    def test_all_tokens_in_one_arrival(self) -> None:
        """Dividing the zero-length decode phase would report an infinitely fast engine."""
        self.assertIsNone(
            request_metrics(RequestTrace(**trace([0.5, 0.50001], 8))).tpot_s
        )

    def test_arrivals_of_several_tokens(self) -> None:
        """ITL is the gap that a reader sees; TPOT spreads it over the tokens."""
        m = request_metrics(RequestTrace(**trace([1.0, 1.4, 1.40001, 1.8], 9)))
        self.assertEqual(
            len(m.itl_s), 2, "output that the network split is one arrival"
        )
        self.assertAlmostEqual(m.itl_s[0], 0.4)
        self.assertAlmostEqual(m.tpot_s, 0.1)
        self.assertEqual(m.tokens_per_arrival, 3)

    def test_failures(self) -> None:
        for bad in (
            trace([1.0], 1),
            trace([], 2),
            trace([1.0], 2, error="HTTP 500"),
            trace([1.0], 2, end_s=None),
        ):
            self.assertIsNotNone(failure(RequestTrace(**bad), 2))
        self.assertIsNone(failure(RequestTrace(**trace([1.0, 2.0], 2)), 2))


class CaseTests(unittest.TestCase):
    def test_throughput_covers_the_whole_batch(self) -> None:
        m = case_metrics(point([trace([1.0, 2.0], 2), trace([1.0, 4.0], 2)]), 2, 0.5)
        self.assertEqual(m.batch_tok_per_s.p50, 4 / 4)
        self.assertEqual(m.total_tok_per_s.p50, (4 + 16) / 4)
        self.assertEqual(m.requests_per_s.p50, 2 / 4)
        self.assertEqual(m.differential_tpot_s.p50, 2.0)
        self.assertEqual(m.roofline_fraction, 0.25)

    def test_a_failed_request_discards_its_batch(self) -> None:
        """The other request of the batch ran alone, so it is faster than batch 2 really is."""
        good = [trace([1.0, 2.0], 2)] * 2
        broken = [trace([0.1, 0.2], 2), trace([], 0, error="HTTP 500")]
        m = case_metrics(point(good, broken), 2, None)
        self.assertEqual(m.ttft_s.count, 2)
        self.assertEqual(
            (m.requests, m.failed_requests, m.incomplete_batches), (4, 1, 1)
        )
        self.assertEqual(m.failure_reasons, ["HTTP 500"])

    def test_all_requests_failed(self) -> None:
        m = case_metrics(point([trace([], 0, error="x")] * 2), 2, None)
        self.assertEqual(
            m.latency_source, "stream", "T(1) must not silently replace a failed stream"
        )
        for name in (
            "ttft_s",
            "itl_s",
            "tpot_s",
            "end_to_end_s",
            "batch_tok_per_s",
            "tokens_per_arrival",
        ):
            self.assertIsNone(getattr(m, name), name)
        self.assertEqual(m.failed_requests, 2)

    def test_an_engine_that_does_not_stream(self) -> None:
        m = case_metrics(point(), 2, None)
        self.assertEqual((m.ttft_s.p50, m.end_to_end_s.p50), (1.0, 3.0))
        self.assertEqual(
            (m.itl_s, m.tpot_s, m.latency_source), (None, None, "whole batch")
        )
        self.assertAlmostEqual(m.batch_tok_per_s.p50, 4 / 3)


class RatioTests(unittest.TestCase):
    def test_what_all_engines_share_in_a_round_cancels(self) -> None:
        """The GPU is slower in the second round. The ratio is 1.1 in both."""
        ratio = tpot_ratio([1.1, 2.2, 1.1], [1.0, 2.0, 1.0])
        self.assertAlmostEqual(ratio.mean, 1.1)
        self.assertTrue(ratio.is_significant)

    def test_the_interval_is_that_of_student(self) -> None:
        """Logs -d, 0, d: mean 0, standard deviation d, and t = 4.303 for three rounds."""
        d = 0.01
        ratio = tpot_ratio([math.exp(-d), 1.0, math.exp(d)], [1.0] * 3)
        self.assertAlmostEqual(math.log(ratio.high), 4.303 * d / math.sqrt(3))
        self.assertFalse(ratio.is_significant)

    def test_one_round_proves_nothing(self) -> None:
        ratio = tpot_ratio([2.0], [1.0])
        self.assertIsNone(ratio.low)
        self.assertFalse(ratio.is_significant)
