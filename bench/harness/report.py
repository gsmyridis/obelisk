"""Turn a run directory's result JSONs into a markdown summary.

    python -m harness.report results/<run-id>

For each model: one row per backend, one column per batch size. A cell shows median TPOT
and its fraction of the memory-bandwidth roofline (100% = streaming weights + KV at
datasheet peak, so ~90% is the practical ceiling).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .modelinfo import roofline_tpot_s


def load(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("*.json"))
            if p.name != "system.json"]


def summary_markdown(results: list[dict]) -> str:
    if not results:
        return "No results.\n"
    first = results[0]
    gpu, w = first["system"].get("gpu"), first["workload"]
    peak_bw = gpu and gpu.get("peak_hbm_bw")
    lines = [f"# Decode benchmark — run {first['run_id']}", ""]
    if gpu:
        bw = f"{peak_bw / 1e12:.2f} TB/s" if peak_bw else "unknown"
        lines.append(f"GPU: **{gpu['name']}** · driver {gpu['driver']} · CUDA {gpu['cuda_driver_api']} · peak HBM {bw}")
    else:
        lines.append("GPU: none (simulated run)")
    lines += [
        f"Workload: prompt {w['prompt_len']} · decode {w['decode_len']} · "
        f"{w['repeats']} repeats after {w['warmup']} warmup · greedy · bf16",
        "",
        "Cells: median TPOT in ms (% of roofline). Throughput = batch / TPOT.",
        "",
    ]

    batches = w["batch_sizes"]
    for model in dict.fromkeys(r["model"] for r in results):
        rows = [r for r in results if r["model"] == model]
        info = rows[0]["model_info"]
        lines += [f"## {model}", ""]
        if info:
            lines.append(f"Weights streamed per step: {info['weight_bytes_per_step'] / 1e9:.2f} GB "
                         f"· KV per token: {info['kv_bytes_per_token'] / 1e3:.1f} KB"
                         if info.get("weight_bytes_per_step") else "MoE: no roofline")
            lines.append("")
        lines.append("| backend | " + " | ".join(f"B={b}" for b in batches) + " |")
        lines.append("|---|" + "---|" * len(batches))
        floor = [roofline_tpot_s(info, b, w["prompt_len"], w["decode_len"], peak_bw) for b in batches]
        if any(floor):
            lines.append("| *roofline* | " + " | ".join(f"*{f * 1e3:.3f}*" if f else "—" for f in floor) + " |")
        for r in rows:
            by_batch = {p["batch"]: p for p in r["points"]}
            cells = []
            for b, f in zip(batches, floor, strict=True):
                p = by_batch.get(b)
                if p is None:
                    cells.append("✗" if r["error"] else "—")
                    continue
                t = p["tpot_s"]["median"]
                cells.append(f"{t * 1e3:.3f}" + (f" ({f / t:.0%})" if f else ""))
            lines.append(f"| {r['backend']['name']} | " + " | ".join(cells) + " |")
        lines += ["", "| backend | " + " | ".join(f"tok/s B={b}" for b in batches) + " |",
                  "|---|" + "---|" * len(batches)]
        for r in rows:
            by_batch = {p["batch"]: p for p in r["points"]}
            lines.append(f"| {r['backend']['name']} | " + " | ".join(
                f"{by_batch[b]['decode_tok_per_s']:.0f}" if b in by_batch else "—" for b in batches) + " |")
        lines.append("")

    lines += ["## Versions", ""]
    for r in results:
        v = ", ".join(f"{k} {val}" for k, val in r["backend"].get("versions", {}).items() if val)
        if rev := r["backend"].get("compiler_revision"):
            v += f", compiler {rev}"
        if note := r["backend"].get("note"):
            v += f"; {note}"
        lines.append(f"- **{r['backend']['name']}** ({r['model']}): {v or '—'}")

    checked = [r for r in results if r["backend"].get("matches_huggingface")]
    if checked:
        lines += ["", "## Correctness", "",
                  "Greedy tokens against eager HuggingFace, up to each sequence's first near-tie.", ""]
        for r in checked:
            per_batch = ", ".join(
                f"B={b}: {c['tokens_compared']} tokens equal (shortest sequence {c['min_prefix']})"
                for b, c in r["backend"]["matches_huggingface"].items())
            lines.append(f"- **{r['backend']['name']}** ({r['model']}): {per_batch}")

    failed = [r for r in results if r["error"]]
    if failed:
        lines += ["", "## Failures", ""]
        for r in failed:
            last = r["error"].strip().splitlines()[-1]
            lines.append(f"- **{r['backend']['name']}** on {r['model']}: `{last}` (see logs/)")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    text = summary_markdown(load(run_dir))
    (run_dir / "summary.md").write_text(text)
    print(text)
