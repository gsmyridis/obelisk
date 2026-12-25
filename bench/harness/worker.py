"""Runs inside one backend's venv: measure every batch size for one (backend, model).

    python -m harness.worker JOB.json

The job file (written by run.py) carries everything resolved; the result goes to
job["result_path"]. Kept free of tomllib/config so it runs on any Python >= 3.10.
"""

from __future__ import annotations

import importlib.metadata
import json
import random
import signal
import sys
import time
import traceback
from pathlib import Path

from . import backends, protocol


def _versions(names: list[str]) -> dict[str, str | None]:
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text())
    w = job["workload"]
    result_path = Path(job["result_path"])
    result = {
        "schema": 1,
        "run_id": job["run_id"],
        "backend": {
            "name": job["backend"]["name"],
            "kind": job["backend"]["kind"],
            "versions": _versions(job["backend"]["report_versions"]),
        },
        "model": job["model"],
        "model_info": job["model_info"],
        "system": job["system"],
        "workload": w,
        "points": [],
        "error": None,
    }

    def expire(*_: object) -> None:
        raise TimeoutError(f"worker_timeout_s = {w['worker_timeout_s']} is over")

    signal.signal(signal.SIGTERM, expire)  # sent by run.py; the handlers below then clean up

    gen = None
    try:
        gen = backends.make(job, result_path.parent / "logs")
        result["backend"].update(gen.describe())
        t0 = time.monotonic()
        gen.start()
        result["startup_s"] = time.monotonic() - t0
        rng = random.Random(w["seed"])
        for batch in w["batch_sizes"]:
            point = protocol.measure(
                gen, batch=batch, prompt_len=w["prompt_len"], decode_len=w["decode_len"],
                warmup=w["warmup"], repeats=w["repeats"], rng=rng,
            )
            print(f"[{job['backend']['name']}] {job['model']} B={batch}: "
                  f"TPOT {point['tpot_s']['median'] * 1e3:.3f} ms", flush=True)
            result["points"].append(point)
    except Exception:
        # Keep whatever batch sizes finished; the report shows the error.
        result["error"] = traceback.format_exc()
        print(result["error"], file=sys.stderr, flush=True)
    finally:
        if gen is not None:
            result["backend"].update(gen.describe())  # may have learned more while running
            gen.stop()
        result_path.write_text(json.dumps(result, indent=2))
    return 1 if result["error"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
