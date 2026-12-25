"""(Pod) Create one venv per backend env, download model weights, generate reference tokens.

    python -m harness.provision --config configs/decode.toml [--backends ...] [--models ...]

Each engine pins its own torch/CUDA stack, so they cannot share an environment. A venv is
skipped when its stamp file matches the requested package list, so re-running on a kept
pod only installs what changed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from . import config

BENCH_ROOT = Path(__file__).resolve().parent.parent
ENVS = BENCH_ROOT / "envs"


def sh(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def provision_env(name: str, packages: list[str], uv_args: list[str], setup: str | None, python: str) -> None:
    env = ENVS / name
    stamp = env / ".obelisk-bench-packages"
    want = "\n".join([*sorted(packages), *uv_args, *([(BENCH_ROOT / setup).read_text()] if setup else [])])
    if stamp.exists() and stamp.read_text() == want:
        print(f"env {name}: up to date", flush=True)
        return
    if env.exists():
        shutil.rmtree(env)
    sh("uv", "venv", "--python", python, str(env))
    # --torch-backend=auto picks the PyTorch wheel index matching the host driver's CUDA.
    if packages:
        sh("uv", "pip", "install", "--python", str(env / "bin" / "python"), "--torch-backend=auto",
           *uv_args, *packages)
    if setup:
        sh("bash", str(BENCH_ROOT / setup), str(env))
    stamp.write_text(want)


def download(model: str) -> None:
    sh("uvx", "--from", "huggingface_hub", "hf", "download", model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backends", nargs="*")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()

    cfg = config.load(args.config)
    python = cfg.pod.get("python", "3.12")
    backends = cfg.select(args.backends)
    for name, spec in cfg.envs(backends).items():
        provision_env(name, spec.packages, spec.uv_args, spec.setup, python)
    print(f"HF_HOME={os.environ.get('HF_HOME')}", flush=True)
    for model in args.models or cfg.workload.models:
        download(model)
        if any(b.kind in config.CHECKED_KINDS for b in backends):
            golden(model, ENVS / cfg.reference().env)


def golden(model: str, env: Path) -> None:
    """Generates the tokens that a compiler must reproduce, once per pod."""
    out = BENCH_ROOT / "golden" / f"{model.replace('/', '--')}.json"
    if out.exists():
        print(f"golden {model}: up to date", flush=True)
        return
    sh(str(env / "bin" / "python"), "-m", "harness.golden", model, str(out))


if __name__ == "__main__":
    main()
