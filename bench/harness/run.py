"""Runs every engine on every model, one worker process per round, and writes the report.

    python -m harness.run --run-id ID [--workload decode] [--engines ...] [--models ...]

Workers run one after another on one GPU, and one that exits frees all its GPU memory. An
engine that fails is recorded and skipped: a machine hour is too expensive to lose to one engine's
bug. The machine must be set up, see `cli.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

from . import report, results
from .config import BENCH_DIR, CONFIGS, EngineCatalog, EngineConfig, Workload
from .gpu import describe_system
from .roofline import bytes_per_step
from .status import status

RESULTS = BENCH_DIR / "results"


def main() -> None:
    """Runs what the command line selects on this machine."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workload", default="decode")
    parser.add_argument("--engines", nargs="*")
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()
    run(args.run_id, args.workload, args.engines, args.models)


def run(
    run_id: str,
    workload_name: str,
    engine_names: list[str] | None,
    models: list[str] | None,
    results_dir: Path = RESULTS,
) -> Path:
    """Runs the benchmark on this machine and returns the directory of its results."""
    workload_path = CONFIGS / "workloads" / f"{workload_name}.toml"
    workload = Workload.load(workload_path)
    engines = EngineCatalog.load(CONFIGS / "engines.toml").select(
        engine_names or workload.engines
    )
    run_dir = results_dir / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    system = describe_system()
    (run_dir / "system.json").write_text(json.dumps(system, indent=2))
    # Workers read these copies, so the recorded configs are the ones that ran.
    shutil.copy(workload_path, run_dir / "workload.toml")
    shutil.copy(CONFIGS / "engines.toml", run_dir / "engines.toml")
    print(f"run {run_id}: GPU={system['gpu'] and system['gpu']['name']}", flush=True)

    for model in models or workload.models:
        for round_number, engine in _schedule(engines, workload.rounds):
            name = results.result_name(engine.name, model, round_number)
            of_rounds = f", round {round_number} of {workload.rounds}"
            status(
                f"{engine.name} starts on {model}{of_rounds if workload.rounds > 1 else ''}"
            )
            failure = _run_worker(
                engine, model, round_number, run_dir, workload.engine_timeout_s
            )
            result_path = run_dir / f"{name}.json"
            if not result_path.exists():
                # The worker died before writing: OOM kill, missing venv, ...
                info = bytes_per_step(model)
                result = results.new_result(
                    run_id, engine, model, round_number, workload, system, info
                )
                results.write_result(result_path, {**result, "error": failure})
            if error := json.loads(result_path.read_text())["error"]:
                status(f"{engine.name} failed: {error.strip().splitlines()[-1]}")

    report.write_report(run_dir)
    return run_dir


def _schedule(
    engines: list[EngineConfig], rounds: int
) -> list[tuple[int, EngineConfig]]:
    """Every engine once per round. Every other round goes backwards, so that a GPU that gets slower
    during the run does not always slow down the same engine."""
    return [
        (i + 1, engine)
        for i in range(rounds)
        for engine in (engines if i % 2 == 0 else reversed(engines))
    ]


def _run_worker(
    engine: EngineConfig, model: str, round_number: int, run_dir: Path, timeout_s: int
) -> str:
    """Runs one worker and returns how it ended, for the case that it left no result."""
    env = {
        **os.environ,
        "PYTHONPATH": str(BENCH_DIR),
        # Otherwise a library asks HuggingFace for the newest commit, instead of taking the one that
        # was downloaded, which `pinned_revision` names.
        "HF_HUB_OFFLINE": "1",
    }
    python = sys.executable
    if engine.kind != "fake":
        venv = BENCH_DIR / "envs" / engine.env
        python = str(venv / "bin" / "python")
        env["PATH"] = (
            f"{venv / 'bin'}{os.pathsep}{env['PATH']}"  # so `vllm`, `max` resolve to this venv
        )
        env["VIRTUAL_ENV"] = str(venv)
        if not Path(python).exists():
            return f"engine {engine.name!r} is not installed: no {python}"

    name = results.result_name(engine.name, model, round_number)
    command = [
        *(python, "-m", "harness.worker"),
        *(str(run_dir), engine.name, model, str(round_number)),
    ]
    log_path = run_dir / "logs" / f"{name}.worker.log"
    with (
        log_path.open("w") as log,
        subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        ) as process,
    ):

        def expire() -> None:
            status(f"{engine.name} is stopped after {timeout_s} s")
            # First let the worker stop its engine, which would otherwise keep the GPU.
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()

        # A timer, because a hung worker prints nothing and the loop below would wait forever.
        timer = threading.Timer(timeout_s, expire)
        timer.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:  # to the log of the run and to the worker's own
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            process.wait()
        finally:
            timer.cancel()
    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
    return f"{tail}\nworker exited with {process.returncode} without a result"


if __name__ == "__main__":
    main()
