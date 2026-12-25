"""Orchestrator: run every (model, backend) pair, one worker subprocess each.

    python -m harness.run --config configs/decode.toml --run-id ID [--backends ...] [--models ...] [--local]

Pairs run sequentially on one GPU; a worker exiting frees all its GPU memory before the
next starts. A failing backend is recorded and skipped, never fatal — a pod hour is
too expensive to lose to one engine's bug.

--local runs workers with this interpreter instead of envs/<name>/bin/python
(for the fake backend on a laptop).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from . import config, modelinfo, report, sysinfo

BENCH_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--out", default=str(BENCH_ROOT / "results"))
    ap.add_argument("--backends", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--local", action="store_true")
    args = ap.parse_args()

    cfg = config.load(args.config)
    backends = cfg.select(args.backends)
    models = args.models or cfg.workload.models
    run_dir = Path(args.out) / args.run_id
    (run_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)

    system = sysinfo.collect()
    (run_dir / "system.json").write_text(json.dumps(system, indent=2))
    (run_dir / "config.toml").write_text(cfg.path.read_text())
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    print(f"run {args.run_id}: GPU={system['gpu'] and system['gpu']['name']}", flush=True)

    for model in models:
        info = modelinfo.model_info(model, hf_home)
        for backend in backends:
            tag = f"{backend.name}__{model.replace('/', '--')}"
            job = {
                "run_id": args.run_id,
                "backend": backend.to_json(),
                "model": model,
                "model_info": info,
                "system": system,
                "workload": asdict(cfg.workload),
                "result_path": str(run_dir / f"{tag}.json"),
            }
            job_path = run_dir / "jobs" / f"{tag}.json"
            job_path.write_text(json.dumps(job, indent=2))
            run_worker(backend, job_path, run_dir / "logs" / f"{tag}.worker.log",
                       cfg.workload.worker_timeout_s, args.local)

    summary = report.summary_markdown(report.load(run_dir))
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


def run_worker(backend: config.Backend, job_path: Path, log_path: Path, timeout_s: int, local: bool) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BENCH_ROOT)
    if local or backend.kind == "fake":
        python = sys.executable
    else:
        venv_bin = BENCH_ROOT / "envs" / backend.env / "bin"
        python = str(venv_bin / "python")
        env["PATH"] = f"{venv_bin}{os.pathsep}{env['PATH']}"  # so `vllm`, `max` resolve to this venv
        env["VIRTUAL_ENV"] = str(venv_bin.parent)

    print(f"── {job_path.stem}", flush=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen([python, "-m", "harness.worker", str(job_path)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)

        def expire() -> None:
            print(f"!! {job_path.stem}: stopped after {timeout_s}s", flush=True)
            # First let the worker stop its engine, which would otherwise keep the GPU.
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()

        # A timer, because a hung worker prints nothing and the loop below would wait forever.
        timer = threading.Timer(timeout_s, expire)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:  # tee: pod log + per-worker log
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        finally:
            timer.cancel()

    result_path = Path(json.loads(job_path.read_text())["result_path"])
    if not result_path.exists():  # worker died before writing (OOM-kill, timeout, import error)
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        job = json.loads(job_path.read_text())
        result_path.write_text(json.dumps({
            "schema": 1, "run_id": job["run_id"],
            "backend": {"name": backend.name, "kind": backend.kind, "versions": {}},
            "model": job["model"], "model_info": job["model_info"], "system": job["system"],
            "workload": job["workload"], "points": [],
            "error": f"worker exited with {proc.returncode} without a result:\n{tail}",
        }, indent=2))


if __name__ == "__main__":
    main()
