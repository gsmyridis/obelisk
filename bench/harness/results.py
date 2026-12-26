"""Result files: one per (engine, model), holding raw samples and what is needed to read them.

No metric is stored in them. `report.py` derives every number, so an old run can be reported again
with new definitions. Files of schema 1, which stored `backend` and timed only the differential
pass, are converted when they are read.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .config import EngineConfig, Workload, slug

SCHEMA = 2

_KINDS_OF_SCHEMA_1 = {"hf_torch": "huggingface"}
_PROMPT_PROCESSING_OF_SCHEMA_1 = {"obelisk": "token_by_token", "mpk": "one_token"}


def result_name(engine: str, model: str) -> str:
    """The stem of the files of one (engine, model) in a run directory."""
    return f"{engine}__{slug(model)}"


def new_result(
    run_id: str,
    engine: EngineConfig,
    model: str,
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
    """Every result of a run, in the current schema.

    Raises:
        SystemExit: If a file has a schema that this version does not know.
    """
    return [
        _upgrade(json.loads(p.read_text()), p)
        for p in sorted(run_dir.glob("*__*.json"))
    ]


def _upgrade(result: dict, path: Path) -> dict:
    if result.get("schema") == SCHEMA:
        return result
    if result.get("schema") != 1:
        raise SystemExit(
            f"{path} has schema {result.get('schema')!r}; this version reads 1 and {SCHEMA}"
        )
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
    return {**result, "schema": SCHEMA, "engine": engine, "points": points}
