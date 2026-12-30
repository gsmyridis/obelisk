"""Summarizes what `mac.run` recorded, as Markdown.

    python -m mac.report results/mac/*.jsonl

`mac/README.md` defines the columns.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from harness import roofline

from .run import step_ms

MEASURED_LIMIT = 387e9
"""Bytes per second that an M4 Max with 32 cores streamed at best, see docs/apple/Hardware.md. On
paper it is 410 GB/s."""


def bytes_per_step(case: dict) -> float:
    """What a step reads: the weights that it uses, and the cached keys and values so far."""
    info = roofline.bytes_per_step(case["model"])
    snapshot = roofline.find_snapshot(case["model"])
    if info is None or snapshot is None:
        raise SystemExit(f"the checkpoint of {case['model']} is needed to count bytes")
    weights = info["weight_bytes_per_step"]
    if weights is None:
        weights = _moe_bytes(snapshot, case["batch"])
    cached = case["prompt_len"] + case["new_tokens"] / 2
    return weights + case["batch"] * cached * info["kv_bytes_per_token"]


def _moe_bytes(snapshot: Path, batch: int) -> float:
    """Counts the experts of every row. Rows that choose the same one could share it, so this is an
    upper bound for more than one row."""
    config = json.loads((snapshot / "config.json").read_text())
    num_experts = config.get("num_local_experts") or config["num_experts"]
    share = config["num_experts_per_tok"] / num_experts
    tensors: dict[str, int] = {}
    for file in snapshot.glob("*.safetensors"):
        tensors.update(roofline._tensor_bytes(file))
    stacked = (".experts.", ".switch_mlp.")
    experts = sum(s for name, s in tensors.items() if any(k in name for k in stacked))
    embedding = sum(s for name, s in tensors.items() if "embed_tokens" in name)
    rest = sum(tensors.values()) - experts - embedding
    return rest + experts * share * batch


def gaps_ms(records: list[dict]) -> np.ndarray:
    """The time between every two tokens that follow each other, where it is known."""
    gaps = [
        np.diff(sample["arrivals_s"])
        for record in records
        for sample in record["samples"]
        if len(sample["arrivals_s"]) > 2
    ]
    return np.concatenate(gaps) * 1e3 if gaps else np.array([])


def _checked(records: list[dict]) -> str:
    """What the token checks found. Every start checks the same prompts, so the worst one counts."""
    check = min((r["check"] for r in records), key=lambda c: c["agree"])
    text = f"{check['agree']}/{check['prompts']}"
    predictions = check.get("predictions")
    if predictions is None:
        return text
    if "error" in predictions:
        return f"{text}, predictions differ"
    far, compared = predictions["outliers"], predictions["tokens_compared"]
    return f"{text}, {compared - far}/{compared}"


def table(records: list[dict]) -> str:
    """The table of one model and batch size."""
    engines = defaultdict(list)
    for record in records:
        engines[record["engine"]].append(record)
    case = records[0]["case"]
    size = bytes_per_step(case)
    ran = {n: [r for r in rs if "samples" in r] for n, rs in engines.items()}
    medians = {
        name: statistics.median(ms for r in rs for ms in step_ms(r))
        for name, rs in ran.items()
        if rs
    }
    lines = [
        f"### {case['model']}, batch {case['batch']}",
        "",
        f"A step reads {size / 1e9:.2f} GB, which takes {size / MEASURED_LIMIT * 1e3:.2f} ms at "
        f"{MEASURED_LIMIT / 1e9:.0f} GB/s.",
        "",
        "| Engine | ms/step | p10 to p90 | p99 of steps | tok/s | GB/s | of limit | TTFT ms "
        "| against Obelisk | tokens agree |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in sorted(medians, key=lambda n: medians[n]):
        rs, ms = ran[name], medians[name]
        runs = [x for r in rs for x in step_ms(r)]
        low, high = np.percentile(runs, [10, 90])
        gaps = gaps_ms(rs)
        worst = f"{np.percentile(gaps, 99):.2f}" if gaps.size else ""
        first = statistics.median(s["arrivals_s"][0] for r in rs for s in r["samples"])
        rate = size / ms * 1e3
        lines.append(
            f"| {name} | {ms:.2f} | {low:.2f} to {high:.2f} | {worst} "
            f"| {case['batch'] * 1e3 / ms:.1f} | {rate / 1e9:.0f} "
            f"| {100 * rate / MEASURED_LIMIT:.0f}% | {first * 1e3:.0f} "
            f"| {_against_obelisk(rs, ran.get('obelisk', []))} | {_checked(rs)} |"
        )
    for name, rs in engines.items():
        failed = [r for r in rs if "error" in r]
        if failed:
            reason = failed[0]["error"].strip().splitlines()[-1][:300]
            lines.append(f"\n{name} failed {len(failed)} of {len(rs)} times: {reason}")
    return "\n".join(lines)


def _against_obelisk(records: list[dict], obelisk: list[dict]) -> str:
    """How much longer a step takes, from the rounds with both, and the range of those."""
    ours = {r["round"]: statistics.median(step_ms(r)) for r in obelisk}
    ratios = [
        statistics.median(step_ms(r)) / ours[r["round"]] - 1
        for r in records
        if r["round"] in ours
    ]
    if not ratios or records is obelisk:
        return ""
    middle = statistics.median(ratios)
    return f"{middle:+.1%} ({min(ratios):+.1%} to {max(ratios):+.1%})"


def main() -> None:
    """Prints a table for each case in the given files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    files = parser.parse_args().files
    records = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    cases = defaultdict(list)
    for record in records:
        cases[tuple(record["case"].values())].append(record)
    states = [r[k] for r in records for k in ("before", "after") if k in r]
    print("machine:", json.dumps(records[0]["machine"]))
    print("power:", *{s["power"] for s in states})
    print("low power mode:", *{s["low_power_mode"] for s in states})
    print("thermal pressure:", *{s["thermal"] for s in states})
    versions = {k: v for r in records for k, v in r["versions"].items() if v}
    versions["obelisk"] = {
        r["engine_info"]["version"]: ""
        for r in records
        if r["engine"] == "obelisk" and "engine_info" in r
    }
    for name, packages in versions.items():
        print(f"{name}:", ", ".join(f"{k} {v}".strip() for k, v in packages.items()))
    for some in cases.values():
        print("\n" + table(some))


if __name__ == "__main__":
    main()
