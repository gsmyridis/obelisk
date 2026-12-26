"""Metrics -> `summary.md` for people and `metrics.json` with every statistic.

Everything is derived from the raw samples in the result files, so `cli.py report RUN_DIR` gives
the same tables again. METRICS.md defines the columns.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from .metrics import (
    PROMPT_PROCESSING,
    BatchSizeMetrics,
    Distribution,
    batch_size_metrics,
)
from .results import load_results
from .roofline import roofline_tpot_s

NOT_MEASURED = "—"
FAILED = "✗"


def write_report(run_dir: Path) -> None:
    """Writes the report of a run into its directory."""
    results = load_results(run_dir)
    (run_dir / "summary.md").write_text(summary_markdown(results))
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_json(results), indent=2, allow_nan=False)
    )


def metrics_json(results: list[dict]) -> list[dict]:
    """Every statistic of every engine, model and batch size."""
    return [
        {
            "engine": r["engine"]["name"],
            "model": r["model"],
            "startup_s": r.get("startup_s"),
            "prompt_processing": r["engine"].get("prompt_processing"),
            "batch_sizes": [asdict(m) for m in metrics_by_batch(r).values()],
            "error": r["error"],
        }
        for r in results
    ]


def summary_markdown(results: list[dict]) -> str:
    """The tables that people read."""
    if not results:
        return "No results.\n"
    first = results[0]
    gpu, w = first["system"].get("gpu"), first["workload"]
    lines = [f"# Decode benchmark: run {first['run_id']}", ""]
    if gpu:
        peak = gpu.get("peak_hbm_bw")
        bandwidth = f"{peak / 1e12:.2f} TB/s" if peak else "unknown"
        lines.append(
            f"GPU: **{gpu['name']}** · driver {gpu['driver']} · "
            f"CUDA {gpu['cuda_driver_api']} · peak HBM {bandwidth}"
        )
    else:
        lines.append("GPU: none (simulated run)")
    lines.append(
        f"Workload: prompt {w['prompt_len']} · decode {w['decode_len']} · "
        f"{w['repeats']} repeats after {w['warmup']} warmup · "
        f"{w.get('latency_repeats', 0)} latency repeats · greedy · bf16"
    )
    lines.append("")
    for model in dict.fromkeys(r["model"] for r in results):
        lines += _model_section(model, [r for r in results if r["model"] == model])
    lines += _versions_section(results)
    lines += _correctness_section(results)
    lines += _failures_section(results)
    return "\n".join(lines) + "\n"


# =======================================================================
# SECTIONS
# =======================================================================


def _model_section(model: str, results: list[dict]) -> list[str]:
    info, batches = results[0]["model_info"], results[0]["workload"]["batch_sizes"]
    lines = [f"## {model}", ""]
    if info and info.get("weight_bytes_per_step"):
        weights, kv = (
            info["weight_bytes_per_step"] / 1e9,
            info["kv_bytes_per_token"] / 1e3,
        )
        lines += [
            f"Weights streamed per step: {weights:.2f} GB · KV per token: {kv:.1f} KB",
            "",
        ]
    elif info:
        lines += ["MoE: no roofline", ""]
    metrics = [metrics_by_batch(r) for r in results]
    names = [r["engine"]["name"] for r in results]

    def by_batch(cell: Callable[[BatchSizeMetrics], str]) -> list[list[str]]:
        rows = []
        for name, result, of_batch in zip(names, results, metrics, strict=True):
            missing = FAILED if result["error"] else NOT_MEASURED
            rows.append(
                [
                    name,
                    *(cell(of_batch[b]) if b in of_batch else missing for b in batches),
                ]
            )
        return rows

    def tpot(m: BatchSizeMetrics) -> str:
        share = f" ({m.roofline_fraction:.0%})" if m.roofline_fraction else ""
        return f"{m.differential_tpot_s.p50 * 1e3:.3f}{share}"

    header = ["engine", *(f"B={b}" for b in batches)]
    floors = [roofline_s(results[0], b) for b in batches]
    floor_row = (
        [["*roofline*", *(f"*{f * 1e3:.3f}*" if f else NOT_MEASURED for f in floors)]]
        if any(floors)
        else []
    )
    lines += ["### Differential TPOT, median ms (share of the roofline)", ""]
    lines += _table(header, floor_row + by_batch(tpot))
    lines += ["### Decode throughput, tok/s over the batch (B / differential TPOT)", ""]
    lines += _table(header, by_batch(lambda m: f"{m.decode_tok_per_s:.0f}"))

    footnotes = _Footnotes()

    def marked(name: str, result: dict) -> str:
        why = PROMPT_PROCESSING[result["engine"].get("prompt_processing", "prefill")]
        if why is None:
            return name
        note = "TTFT, E2E and the throughputs are not comparable with other engines"
        return f"{name} {footnotes.mark(f'{note}: {why}')}"

    for b in batches:
        rows = [
            _latency_row(marked(name, r), of_batch[b], footnotes)
            for name, r, of_batch in zip(names, results, metrics, strict=True)
            if b in of_batch
        ]
        if rows:
            lines += [
                f"### Latency and throughput at B={b}",
                "",
                *_table(_LATENCY_HEADER, rows),
            ]
    return lines + footnotes.lines()


_LATENCY_HEADER = [
    *(
        "engine",
        "TTFT p50 ms",
        "TTFT p90 ms",
        "ITL p50 ms",
        "ITL p99 ms",
        "TPOT p50 ms",
        "E2E p50 s",
    ),
    *(
        "tok/s per seq.",
        "tok/s batch",
        "tok/s incl. input",
        "req/s",
        "tok/arrival",
        "peak GB",
        "failed",
    ),
]


def _latency_row(name: str, m: BatchSizeMetrics, footnotes: _Footnotes) -> list[str]:
    def show(
        d: Distribution | None, percentile: str, scale: float = 1.0, digits: int = 0
    ) -> str:
        return _number(d and getattr(d, percentile), scale, digits)

    ttft = show(m.ttft_s, "p50", 1e3, 1)
    if m.latency_source != "stream":
        ttft += " " + footnotes.mark(
            "No stream was recorded: TTFT is the time of a whole request for one token"
        )
    return [
        name,
        ttft,
        show(m.ttft_s, "p90", 1e3, 1),
        show(m.itl_s, "p50", 1e3, 3),
        show(m.itl_s, "p99", 1e3, 3),
        show(m.tpot_s, "p50", 1e3, 3),
        show(m.end_to_end_s, "p50", 1, 3),
        show(m.sequence_tok_per_s, "p50"),
        show(m.batch_tok_per_s, "p50"),
        show(m.total_tok_per_s, "p50"),
        show(m.requests_per_s, "p50", 1, 2),
        _number(m.tokens_per_arrival, 1, 2),
        _number(m.peak_gpu_memory_bytes, 1e-9, 1),
        f"{m.failed_requests}/{m.requests}" if m.requests else NOT_MEASURED,
    ]


class _Footnotes:
    """Marks numbers that are not comparable with those of other engines, and says why."""

    def __init__(self) -> None:
        self._marks: dict[str, str] = {}

    def mark(self, note: str) -> str:
        """The mark of a note, which `lines` then explains."""
        return self._marks.setdefault(note, "\\*" * (len(self._marks) + 1))

    def lines(self) -> list[str]:
        return [
            line
            for note, mark in self._marks.items()
            for line in (f"{mark} {note}.", "")
        ]


def _versions_section(results: list[dict]) -> list[str]:
    lines = ["## Versions", ""]
    for r in results:
        engine = r["engine"]
        parts = [
            f"{package} {version}"
            for package, version in engine.get("versions", {}).items()
            if version
        ]
        if revision := engine.get("compiler_revision"):
            parts.append(f"compiler {revision}")
        if note := engine.get("note"):
            parts.append(note)
        lines.append(
            f"- **{engine['name']}** ({r['model']}): {', '.join(parts) or NOT_MEASURED}"
        )
    return lines


def _correctness_section(results: list[dict]) -> list[str]:
    lines = []
    for r in results:
        if checks := r["engine"].get("matches_huggingface"):
            per_batch = ", ".join(
                f"B={b}: {c['tokens_compared']} tokens equal (shortest sequence {c['min_prefix']})"
                for b, c in checks.items()
            )
            lines.append(f"- **{r['engine']['name']}** ({r['model']}): {per_batch}")
    if not lines:
        return []
    intro = (
        "Greedy tokens against eager HuggingFace, up to each sequence's first near-tie."
    )
    return ["", "## Correctness", "", intro, "", *lines]


def _failures_section(results: list[dict]) -> list[str]:
    lines = []
    for r in results:
        who = f"**{r['engine']['name']}** on {r['model']}"
        if r["error"]:
            lines.append(
                f"- {who}: `{r['error'].strip().splitlines()[-1]}` (see logs/)"
            )
        for b, m in metrics_by_batch(r).items():
            if m.failed_requests:
                lines.append(
                    f"- {who}, B={b}: {m.failed_requests} of {m.requests} streamed "
                    f"requests failed, so {m.incomplete_batches} batches are left out: "
                    f"`{'; '.join(m.failure_reasons)[:300]}`"
                )
    return ["", "## Failures", "", *lines] if lines else []


# =======================================================================
# HELPERS
# =======================================================================


def metrics_by_batch(result: dict) -> dict[int, BatchSizeMetrics]:
    """The metrics of one engine on one model."""
    decode_len = result["workload"]["decode_len"]
    return {
        p["batch"]: batch_size_metrics(p, decode_len, roofline_s(result, p["batch"]))
        for p in result["points"]
    }


def roofline_s(result: dict, batch: int) -> float | None:
    """The least time per token that the bandwidth of the HBM allows, if it is known."""
    w, gpu = result["workload"], result["system"].get("gpu")
    peak = gpu and gpu.get("peak_hbm_bw")
    return roofline_tpot_s(
        result["model_info"], batch, w["prompt_len"], w["decode_len"], peak
    )


def _number(value: float | None, scale: float, digits: int) -> str:
    return NOT_MEASURED if value is None else f"{value * scale:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [*("| " + " | ".join(line) + " |" for line in lines), ""]
