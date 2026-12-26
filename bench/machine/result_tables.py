"""The results of a run as coloured tables, for a person at a terminal.

The best value of each comparison is bold and green, and every other one shows its distance from
it. Values that METRICS.md calls not comparable are shown faintly and take no part. With fewer than
two comparable values nothing is best.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rich import box
from rich.columns import Columns
from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from harness.metrics import PROMPT_PROCESSING, BatchSizeMetrics, Distribution
from harness.report import metrics_by_batch, roofline_s

# =======================================================================
# MEASURES
# =======================================================================


@dataclass(frozen=True)
class Measure:
    """One number per engine and batch size."""

    label: str
    value: Callable[[BatchSizeMetrics], float | None]
    digits: int = 0
    lower_is_better: bool | None = None
    """None if neither direction is better."""
    needs: str = ""
    """What must hold for the number to be comparable, see `_is_comparable`."""


def _of(
    field: str, percentile: str, scale: float = 1.0
) -> Callable[[BatchSizeMetrics], float | None]:
    def value(m: BatchSizeMetrics) -> float | None:
        distribution: Distribution | None = getattr(m, field)
        found = distribution and getattr(distribution, percentile)
        return None if found is None else found * scale

    return value


TPOT = Measure(
    "ms per token", _of("differential_tpot_s", "p50", 1e3), 3, lower_is_better=True
)
THROUGHPUT = Measure("tok/s", lambda m: m.decode_tok_per_s, lower_is_better=False)

LATENCIES = [
    Measure("TTFT p50, ms", _of("ttft_s", "p50", 1e3), 1, True, "first token"),
    Measure("TTFT p90, ms", _of("ttft_s", "p90", 1e3), 1, True, "first token"),
    Measure("ITL p50, ms", _of("itl_s", "p50", 1e3), 3, True, "single tokens"),
    Measure("ITL p99, ms", _of("itl_s", "p99", 1e3), 3, True, "single tokens"),
    Measure("TPOT p50, ms", _of("tpot_s", "p50", 1e3), 3, True),
    Measure("E2E p50, s", _of("end_to_end_s", "p50"), 3, True, "prefill"),
    Measure("tok/s per sequence", _of("sequence_tok_per_s", "p50"), 0, False),
    Measure("tok/s of the batch", _of("batch_tok_per_s", "p50"), 0, False, "prefill"),
    Measure("tok/s incl. input", _of("total_tok_per_s", "p50"), 0, False, "prefill"),
    Measure("requests/s", _of("requests_per_s", "p50"), 2, False, "prefill"),
    Measure("tokens per arrival", lambda m: m.tokens_per_arrival, 2),
    Measure("peak GPU memory, GB", lambda m: _scaled(m.peak_gpu_memory_bytes), 1),
]


def _scaled(size: int | None) -> float | None:
    return None if size is None else size / 1e9


def _is_comparable(needs: str, result: dict, m: BatchSizeMetrics) -> bool:
    """The rules of METRICS.md under "What is not comparable" and about the ITL."""
    has_prefill = (
        PROMPT_PROCESSING[result["engine"].get("prompt_processing", "prefill")] is None
    )
    return {
        "": True,
        "prefill": has_prefill,
        "first token": has_prefill and m.latency_source == "stream",
        # A gap between arrivals of several tokens is longer than one between single tokens.
        "single tokens": (m.tokens_per_arrival or 1) < 1.05,
    }[needs]


# =======================================================================
# COMPARISON
# =======================================================================


def compared(
    measure: Measure,
    results: Sequence[dict],
    metrics: Sequence[BatchSizeMetrics | None],
) -> list[Text]:
    """The cells of one measure at one batch size, a cell per engine."""
    values = [m and measure.value(m) for m in metrics]
    takes_part = [
        m is not None and v is not None and _is_comparable(measure.needs, r, m)
        for r, m, v in zip(results, metrics, values, strict=True)
    ]
    candidates = [v for v, ok in zip(values, takes_part, strict=True) if ok and v]
    best = None
    if measure.lower_is_better is not None and len(candidates) > 1:
        best = min(candidates) if measure.lower_is_better else max(candidates)

    cells = []
    for result, value, ok in zip(results, values, takes_part, strict=True):
        if value is None:
            failed = result["error"] is not None
            cells.append(Text("failed", "red") if failed else Text("—", "dim"))
            continue
        shown = f"{value:.{measure.digits}f}"
        if not ok:
            cells.append(Text(f"{shown} *", "dim"))
        elif best is None:
            cells.append(Text(shown))
        elif value == best:
            cells.append(Text(shown, "bold green"))
        else:
            difference = f" {100 * (value / best - 1):+.1f}%"
            cells.append(Text.assemble(shown, (difference, "yellow")))
    return cells


# =======================================================================
# TABLES
# =======================================================================


def result_tables(results: Sequence[dict]) -> list[RenderableType]:
    """Everything to print about a run, from top to bottom."""
    if not results:
        return [Text("no results", "red")]
    shown: list[RenderableType] = [_heading(results[0])]
    for model in dict.fromkeys(r["model"] for r in results):
        shown += _model(model, [r for r in results if r["model"] == model])
    return [*shown, *_notes(results)]


def _heading(result: dict) -> Text:
    gpu, w = result["system"].get("gpu"), result["workload"]
    return Text(
        f"{gpu['name'] if gpu else 'simulated, no GPU'} · prompt {w['prompt_len']} · "
        f"decode {w['decode_len']} · {w['repeats']} repeats · greedy · bf16",
        "dim",
    )


def _model(model: str, results: list[dict]) -> list[RenderableType]:
    batches = results[0]["workload"]["batch_sizes"]
    names = [r["engine"]["name"] for r in results]
    metrics = [metrics_by_batch(r) for r in results]

    def by_batch(measure: Measure, title: str) -> Table:
        """A row per engine, a column per batch size."""
        table = _table(title, ["engine", *(f"B={b}" for b in batches)])
        columns = [
            compared(measure, results, [m.get(b) for m in metrics]) for b in batches
        ]
        for name, *cells in zip(names, *columns, strict=True):
            table.add_row(Text(name, "bold"), *cells)
        return table

    tpot = by_batch(TPOT, "Decode, ms per token")
    floors = [roofline_s(results[0], b) for b in batches]
    if any(floors):
        tpot.add_section()
        cells = [Text(f"{f * 1e3:.3f}" if f else "—", "dim") for f in floors]
        tpot.add_row(Text("HBM limit", "dim"), *cells)
    throughput = by_batch(THROUGHPUT, "Decode, tok/s")

    details = []
    for b in batches:
        of_batch = [m.get(b) for m in metrics]
        table = _table(f"Latency and throughput, B={b}", ["", *names])
        for measure in LATENCIES:
            if any(m and measure.value(m) is not None for m in of_batch):
                table.add_row(measure.label, *compared(measure, results, of_batch))
        if table.row_count:
            details.append(table)
    # `Columns` puts tables next to each other where the terminal is wide enough.
    return [
        Text(f"\n{model}", "bold underline"),
        Columns([tpot, throughput], padding=(0, 4)),
        Columns(details, padding=(0, 4)),
    ]


def _table(title: str, header: Sequence[str]) -> Table:
    table = Table(
        title=title,
        title_style="bold",
        title_justify="left",
        box=box.ROUNDED,
        border_style="dim",
        header_style="bold",
    )
    for i, name in enumerate(header):
        table.add_column(name, justify="right" if i else "left", no_wrap=True)
    return table


def _notes(results: Sequence[dict]) -> list[Text]:
    notes = []
    reasons: dict[str, list[str]] = {}
    for r in results:
        why = PROMPT_PROCESSING[r["engine"].get("prompt_processing", "prefill")]
        if why and r["engine"]["name"] not in reasons.setdefault(why, []):
            reasons[why].append(r["engine"]["name"])
    for why, names in reasons.items():
        notes.append(Text(f"* {', '.join(names)}: not comparable, {why}", "dim"))
    for r in results:
        who = f"{r['engine']['name']} on {r['model']}"
        if checks := r["engine"].get("matches_huggingface"):
            tokens = ", ".join(
                f"{c['tokens_compared']} tokens at B={b}" for b, c in checks.items()
            )
            notes.append(Text(f"✓ {who} matches HuggingFace: {tokens}", "green"))
        if r["error"]:
            last = r["error"].strip().splitlines()[-1]
            notes.append(Text(f"✗ {who} failed: {last}", "bold red"))
        failed = sum(m.failed_requests for m in metrics_by_batch(r).values())
        if failed:
            notes.append(Text(f"✗ {who}: {failed} streamed requests failed", "red"))
    return notes
