"""Metrics -> `summary.md` for people and `metrics.json` with every statistic.

Everything is derived from the raw samples in the result files, so `cli.py report RUN_DIR` gives
the same tables again. METRICS.md defines the columns.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from .config import Case
from .metrics import (
    PROMPT_PROCESSING,
    CaseMetrics,
    Distribution,
    Ratio,
    case_metrics,
    tpot_ratio,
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
    """Every statistic of every engine, model and case."""
    return [
        {
            "engine": r["engine"]["name"],
            "model": r["model"],
            "startup_s": r.get("startup_s"),
            "prompt_processing": r["engine"].get("prompt_processing"),
            "cases": [asdict(m) for m in metrics_by_case(r).values()],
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
        f"Workload: {prompts_of(w)} · decode {w['decode_len']} · "
        f"{w['repeats']} repeats after {w['warmup']} warmup or more · "
        f"{w.get('latency_repeats', 0)} latency repeats · "
        f"{w.get('rounds', 1)} rounds · greedy · bf16"
    )
    lines.append("")
    for model in dict.fromkeys(r["model"] for r in results):
        lines += _model_section(model, [r for r in results if r["model"] == model])
    lines += _conditions_section(results)
    lines += _versions_section(results)
    lines += _correctness_section(results)
    lines += _failures_section(results)
    return "\n".join(lines) + "\n"


# =======================================================================
# SECTIONS
# =======================================================================


def _model_section(model: str, results: list[dict]) -> list[str]:
    info, w = results[0]["model_info"], results[0]["workload"]
    batches, prompt_lens = w["batch_sizes"], w["prompt_lens"]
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
    metrics = [metrics_by_case(r) for r in results]
    names = [r["engine"]["name"] for r in results]

    def by_batch(
        cell: Callable[[CaseMetrics], str], prompt_len: int
    ) -> list[list[str]]:
        cases = [Case(b, prompt_len) for b in batches]
        rows = []
        for name, result, of_case in zip(names, results, metrics, strict=True):
            missing = FAILED if result["error"] else NOT_MEASURED
            rows.append(
                [
                    name,
                    *(cell(of_case[c]) if c in of_case else missing for c in cases),
                ]
            )
        return rows

    def tpot(m: CaseMetrics) -> str:
        share = f" ({m.roofline_fraction:.0%})" if m.roofline_fraction else ""
        return f"{m.differential_tpot_s.p50 * 1e3:.3f}{share}"

    header = ["engine", *(f"B={b}" for b in batches)]
    for p in prompt_lens:
        at = at_prompt(p, w)
        floors = [roofline_s(results[0], Case(b, p)) for b in batches]
        floor_row = (
            [
                [
                    "*roofline*",
                    *(f"*{f * 1e3:.3f}*" if f else NOT_MEASURED for f in floors),
                ]
            ]
            if any(floors)
            else []
        )
        lines += [f"### Differential TPOT, median ms (share of the roofline){at}", ""]
        lines += _table(header, floor_row + by_batch(tpot, p))
        lines += [
            f"### Decode throughput, tok/s over the batch (B / differential TPOT){at}",
            "",
        ]
        lines += _table(header, by_batch(lambda m: f"{m.decode_tok_per_s:.0f}", p))
    lines += _comparison_section(results)

    footnotes = _Footnotes()

    def marked(name: str, result: dict) -> str:
        why = PROMPT_PROCESSING[result["engine"].get("prompt_processing", "prefill")]
        if why is None:
            return name
        note = "TTFT, E2E and the throughputs are not comparable with other engines"
        return f"{name} {footnotes.mark(f'{note}: {why}')}"

    for case in (Case(b, p) for p in prompt_lens for b in batches):
        rows = [
            _latency_row(marked(name, r), of_case[case], footnotes)
            for name, r, of_case in zip(names, results, metrics, strict=True)
            if case in of_case
        ]
        if rows:
            lines += [
                f"### Latency and throughput at B={case.batch}{at_prompt(case.prompt_len, w)}",
                "",
                *_table(_LATENCY_HEADER, rows),
            ]
    return lines + footnotes.lines()


def prompts_of(workload: dict) -> str:
    """The prompt lengths of a workload, which in older results are always equal."""
    shown = f"prompt {', '.join(map(str, workload['prompt_lens']))}"
    mixed = workload.get("mixed_lengths", False)
    return f"{shown} on average, of mixed lengths" if mixed else shown


def at_prompt(prompt_len: int, workload: dict) -> str:
    """What to add to a title if the workload has several prompt lengths."""
    return f", prompt {prompt_len}" if len(workload["prompt_lens"]) > 1 else ""


def _comparison_section(results: list[dict]) -> list[str]:
    compared = comparison(results)
    if compared is None:
        return []
    baseline, ratios = compared
    batches = results[0]["workload"]["batch_sizes"]
    lines = [
        f"### Time per token relative to {baseline}, with the 95% interval over the rounds",
        "",
    ]
    for p in results[0]["workload"]["prompt_lens"]:
        rows = [
            [name, *(_ratio(of_case.get(Case(b, p))) for b in batches)]
            for name, of_case in ratios.items()
        ]
        if at := at_prompt(p, results[0]["workload"]):
            lines += [at.removeprefix(", ").capitalize() + ":", ""]
        lines += _table(["engine", *(f"B={b}" for b in batches)], rows)
    return [
        *lines,
        "Bold: the interval excludes 1, so the difference is more than that between two starts.",
        "",
    ]


def _ratio(ratio: Ratio | None) -> str:
    if ratio is None:
        return NOT_MEASURED
    shown = show_ratio(ratio)
    return f"**{shown}**" if ratio.is_significant else shown


def show_ratio(ratio: Ratio) -> str:
    """A ratio with its interval, or with the reason why there is none."""
    if ratio.low is None or ratio.high is None:
        return f"{ratio.mean:.3f} (one round)"
    return f"{ratio.mean:.3f} ({ratio.low:.3f} to {ratio.high:.3f})"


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


def _latency_row(name: str, m: CaseMetrics, footnotes: _Footnotes) -> list[str]:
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


def _conditions_section(results: list[dict]) -> list[str]:
    """The state of the GPU in each case: a slow run may only have had a slow GPU."""
    rows = []
    for r in results:
        for case, m in metrics_by_case(r).items():
            throttled = m.throttled_fraction
            if m.sm_clock_mhz is None and throttled is None and not m.unstable_warmups:
                continue
            reasons = [
                f"{k} {v:.0%}" for k, v in (throttled or {}).items() if v >= 0.01
            ]
            rows.append(
                [
                    r["engine"]["name"],
                    r["model"],
                    str(case.batch),
                    str(case.prompt_len),
                    _number(m.sm_clock_mhz, 1, 0),
                    _number(m.memory_clock_mhz, 1, 0),
                    _number(m.power_w, 1, 0),
                    NOT_MEASURED if throttled is None else ", ".join(reasons) or "no",
                    "**no**" if m.unstable_warmups else "yes",
                ]
            )
    if not rows:
        return []
    header = [
        *("engine", "model", "B", "prompt", "SM MHz", "memory MHz", "W"),
        *("clocks lowered", "warm"),
    ]
    return ["## State of the GPU", "", *_table(header, rows)]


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
            per_batch = ", ".join(f"B={b}: {_check(c)}" for b, c in checks.items())
            lines.append(f"- **{r['engine']['name']}** ({r['model']}): {per_batch}")
    if not lines:
        return []
    intro = "Output against eager HuggingFace, see `harness/reference_tokens.py`."
    return ["", "## Correctness", "", intro, "", *lines]


def _check(check: dict) -> str:
    compared = check["tokens_compared"]
    if "outliers" not in check:  # the engine generated freely
        return f"{compared} tokens equal (shortest sequence {check['min_prefix']})"
    return (
        f"{check['equal']} of {compared} predictions equal, {check['outliers']} beyond the "
        f"margin, at most {check['largest_gap']:.2f} below the best logit"
    )


def _failures_section(results: list[dict]) -> list[str]:
    lines = []
    for r in results:
        who = f"**{r['engine']['name']}** on {r['model']}"
        if r["error"]:
            lines.append(
                f"- {who}: `{r['error'].strip().splitlines()[-1]}` (see logs/)"
            )
        for case, m in metrics_by_case(r).items():
            if m.failed_requests:
                lines.append(
                    f"- {who}, B={case.batch}, prompt {case.prompt_len}: "
                    f"{m.failed_requests} of {m.requests} streamed requests failed, "
                    f"so {m.incomplete_batches} batches are left out: "
                    f"`{'; '.join(m.failure_reasons)[:300]}`"
                )
    return ["", "## Failures", "", *lines] if lines else []


# =======================================================================
# HELPERS
# =======================================================================


def metrics_by_case(result: dict) -> dict[Case, CaseMetrics]:
    """The metrics of one engine on one model, over all rounds."""
    return _metrics_of(result, result["points"])


def _metrics_of(result: dict, points: list[dict]) -> dict[Case, CaseMetrics]:
    decode_len = result["workload"]["decode_len"]
    cases = [(Case(p["batch"], p["prompt_len"]), p) for p in points]
    return {
        case: case_metrics(point, decode_len, roofline_s(result, case))
        for case, point in cases
    }


def comparison(
    results: Sequence[dict],
) -> tuple[str, dict[str, dict[Case, Ratio]]] | None:
    """Each engine against one baseline on the same model, or None if there was only one round or
    one engine.

    The baseline is Obelisk if it ran, and otherwise the first engine. Only rounds in which both
    engines were timed count.
    """
    if len(results) < 2 or results[0]["workload"].get("rounds", 1) < 2:
        return None
    baseline = next(
        (r for r in results if r["engine"]["kind"] == "obelisk"), results[0]
    )

    def tpots(result: dict) -> dict[Case, dict[int, float]]:
        found: dict[Case, dict[int, float]] = {}
        for number, points in result["rounds"].items():
            for case, m in _metrics_of(result, points).items():
                found.setdefault(case, {})[number] = m.differential_tpot_s.p50
        return found

    base = tpots(baseline)
    ratios: dict[str, dict[Case, Ratio]] = {}
    for result in results:
        if result is baseline:
            continue
        of_case = ratios.setdefault(result["engine"]["name"], {})
        for case, own in tpots(result).items():
            if shared := sorted(own.keys() & base.get(case, {}).keys()):
                of_case[case] = tpot_ratio(
                    [own[r] for r in shared], [base[case][r] for r in shared]
                )
    return baseline["engine"]["name"], ratios


def roofline_s(result: dict, case: Case) -> float | None:
    """The least time per token that the bandwidth of the HBM allows, if it is known."""
    w, gpu = result["workload"], result["system"].get("gpu")
    peak = gpu and gpu.get("peak_hbm_bw")
    return roofline_tpot_s(
        result["model_info"], case.batch, case.prompt_len, w["decode_len"], peak
    )


def _number(value: float | None, scale: float, digits: int) -> str:
    return NOT_MEASURED if value is None else f"{value * scale:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [*("| " + " | ".join(line) + " |" for line in lines), ""]
