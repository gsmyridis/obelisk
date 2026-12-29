"""Result files: one per (engine, model, round), with raw samples and what is needed to read them.

No metric is stored in them. `report.py` derives every number, so an old run can be reported again
with new definitions. Older files are converted when they are read: schema 1 stored `backend` and
timed only the differential pass, schema 2 had one prompt length and one round.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict
from pathlib import Path

from .config import EngineConfig, Workload, slug

SCHEMA = 3

_KINDS_OF_SCHEMA_1 = {"hf_torch": "huggingface"}
_PROMPT_PROCESSING_OF_SCHEMA_1 = {"obelisk": "token_by_token", "mpk": "one_token"}


def result_name(engine: str, model: str, round_number: int) -> str:
    """The stem of the files of one start of an engine in a run directory."""
    return f"{engine}__{slug(model)}__round{round_number}"


def new_result(
    run_id: str,
    engine: EngineConfig,
    model: str,
    round_number: int,
    workload: Workload,
    system: dict,
    info: dict | None,
) -> dict:
    """A result without points, to be filled by the worker, or given an error if that fails."""
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "engine": {"name": engine.name, "kind": engine.kind, "versions": {}},
        "model": model,
        "round": round_number,
        "model_info": info,
        "system": system,
        "workload": asdict(workload),
        "points": [],
        "error": None,
    }


def write_result(path: Path, result: dict) -> None:
    """Writes one result file, completely or not at all."""
    # Written aside, so that a worker killed here leaves no half file. Not indented: there is a
    # number for every token of every request.
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result, allow_nan=False))
    part.replace(path)


def load_results(run_dir: Path) -> list[dict]:
    """The results of a run, one per (engine, model), in the current schema.

    `points` has the samples of all rounds together, and `rounds` has the points of each round by
    its number.

    Raises:
        SystemExit: If a file has a schema that this version does not know.
    """
    by_engine: dict[tuple[str, str], list[dict]] = {}
    for path in sorted(run_dir.glob("*__*.json")):
        result = _upgrade(json.loads(path.read_text()), path)
        key = (result["model"], result["engine"]["name"])
        by_engine.setdefault(key, []).append(result)
    return [
        _merge_rounds(sorted(rounds, key=lambda r: r["round"]))
        for rounds in by_engine.values()
    ]


# =======================================================================
# ROUNDS
# =======================================================================


def _merge_rounds(rounds: list[dict]) -> dict:
    # What an engine says about itself is only complete if it did not fail.
    merged = dict(next((r for r in rounds if not r["error"]), rounds[0]))
    del merged["round"]
    cases: dict[tuple[int, int], list[dict]] = {}
    for result in rounds:
        for point in result["points"]:
            cases.setdefault((point["batch"], point["prompt_len"]), []).append(point)
    errors = [
        f"round {r['round']}: {r['error']}" if len(rounds) > 1 else r["error"]
        for r in rounds
        if r["error"]
    ]
    return {
        **merged,
        "points": [_merge_points(points) for points in cases.values()],
        "rounds": {r["round"]: r["points"] for r in rounds},
        "error": "\n".join(errors) or None,
    }


def _merge_points(points: list[dict]) -> dict:
    observed = [p["prompt_tokens_observed"] for p in points]
    peaks = [p["peak_gpu_memory_bytes"] for p in points]
    return {
        **points[0],
        "prompt_tokens_observed": {
            "min": min(o["min"] for o in observed),
            "max": max(o["max"] for o in observed),
            "mean": statistics.fmean(o.get("mean", o["max"]) for o in observed),
        },
        "peak_gpu_memory_bytes": max((p for p in peaks if p is not None), default=None),
        # Files from before 28 December 2026 have no conditions.
        "conditions": [c for p in points for c in p.get("conditions", [])],
        "differential": [s for p in points for s in p["differential"]],
        "traces": [t for p in points for t in p["traces"]],
    }


# =======================================================================
# OLDER SCHEMAS
# =======================================================================


def _upgrade(result: dict, path: Path) -> dict:
    match result.get("schema"):
        case 1:
            return _from_schema_2(_from_schema_1(result))
        case 2:
            return _from_schema_2(result)
        case 3:
            return result
        case unknown:
            raise SystemExit(
                f"{path} has schema {unknown!r}; this version reads 1 to {SCHEMA}"
            )


def _from_schema_2(result: dict) -> dict:
    prompt_len = result["workload"]["prompt_len"]
    return {
        **result,
        "schema": 3,
        "round": 1,
        "workload": {**result["workload"], "prompt_lens": [prompt_len]},
        "points": [{**p, "prompt_len": prompt_len} for p in result["points"]],
    }


def _from_schema_1(result: dict) -> dict:
    engine = result.pop("backend")
    kind = engine["kind"]
    engine["kind"] = _KINDS_OF_SCHEMA_1.get(kind, kind)
    engine["prompt_processing"] = _PROMPT_PROCESSING_OF_SCHEMA_1.get(kind, "prefill")
    points = [
        {
            "batch": point["batch"],
            "prompt_tokens_observed": point["prompt_tokens_observed"],
            "peak_gpu_memory_bytes": None,
            "differential": [
                {"t_short_s": s["t_short_s"], "t_full_s": s["t_full_s"]}
                for s in point["samples"]
            ],
            "traces": [],
        }
        for point in result["points"]
    ]
    return {**result, "schema": 2, "engine": engine, "points": points}
