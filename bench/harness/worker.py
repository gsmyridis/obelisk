"""Times one engine on one model at every batch size, in that engine's venv.

    python -m harness.worker RUN_DIR ENGINE MODEL

`run.py` starts it. The workload and the engine come from the copies of the configs in the run
directory, and the result goes there too.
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

from . import engines, results
from .config import EngineCatalog, Workload
from .measure import measure_batch_size
from .metrics import batch_size_metrics
from .roofline import bytes_per_step
from .status import status


def main(run_dir: Path, engine_name: str, model: str) -> int:
    """Times one engine and returns the exit status."""
    workload = Workload.load(run_dir / "workload.toml")
    config = EngineCatalog.load(run_dir / "engines.toml").engines[engine_name]
    system = json.loads((run_dir / "system.json").read_text())
    result = results.new_result(
        run_dir.name, config, model, workload, system, bytes_per_step(model)
    )
    result["engine"]["versions"] = _versions(config.report_versions)
    name = results.result_name(engine_name, model)

    def expire(*_: object) -> None:
        raise TimeoutError(f"engine_timeout_s = {workload.engine_timeout_s} is over")

    signal.signal(
        signal.SIGTERM, expire
    )  # sent by run.py; the handlers below then clean up

    engine = None
    try:
        engine = engines.create(config, model, workload, run_dir / "logs" / name)
        result["engine"]["prompt_processing"] = engine.prompt_processing
        started = time.monotonic()
        engine.start()
        result["startup_s"] = time.monotonic() - started
        status(f"{engine_name} is ready after {result['startup_s']:.0f} s")
        rng = random.Random(workload.seed)
        for batch in workload.batch_sizes:
            point = measure_batch_size(engine, batch, workload, rng)
            result["points"].append(point)
            m = batch_size_metrics(point, workload.decode_len, None)
            status(
                f"{engine_name} B={batch}: {m.differential_tpot_s.p50 * 1e3:.3f} ms per token, "
                f"{m.decode_tok_per_s:.0f} tok/s"
            )
    except Exception:
        # An engine can fail in any way. Keep whatever batch sizes finished; the report
        # shows the error.
        result["error"] = traceback.format_exc()
        print(result["error"], file=sys.stderr, flush=True)
    finally:
        if engine is not None:
            result["engine"].update(engine.describe())
            engine.stop()
        results.write_result(run_dir / f"{name}.json", result)
    return 1 if result["error"] else 0


def _versions(packages: list[str]) -> dict[str, str | None]:
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
