"""(Laptop) Compile a model with Obelisk and write what the pod needs to run it.

    pixi run python bench/obelisk_emit.py --models Qwen/Qwen3-1.7B --batches 1 4 16 \
                                          --max-seq-len 4096 --out bench/artifacts

A megakernel is compiled for one batch size, so each gets its own directory:

    <out>/<model>/manifest.json   how it was compiled, and the weights it needs
    <out>/<model>/b<B>/           the megakernel, as `EmittedMojo.save` writes it
    <out>/tests/<graph>/          the small graphs that `obelisk.tests.test_hopper` runs

Compiling here keeps Rust off the pod: it only runs `mojo build`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from obelisk.artifact import BufferRole  # noqa: E402
from obelisk.nn import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from obelisk.tests import test_hopper  # noqa: E402

MODELS = {
    "Qwen/Qwen3-1.7B": Qwen3Config.qwen3_1_7b,
    "Qwen/Qwen3-8B": Qwen3Config.qwen3_8b,
}
GRAPH = "qwen3"


# ── emit ────────────────────────────────────────────────────────────────────
def emit(model: str, config: Qwen3Config, batches: list[int], max_seq: int, out: Path) -> None:
    root = out / model.replace("/", "--")
    weights: set[str] = set()
    kernels = {}
    for batch in batches:
        graph = Qwen3ForCausalLM(config).trace_decode(batch_size=batch, max_seq_len=max_seq, name=GRAPH)
        emitted = graph.emit_mojo()
        emitted.save(root / f"b{batch}")
        weights |= {
            spec.name for spec in (*emitted.buffers, *emitted.init_buffers)
            if spec.role is BufferRole.WEIGHT
        }
        kernels[str(batch)] = {
            "task_families": emitted.num_task_families,
            "event_families": emitted.num_event_families,
            "smem_bytes": emitted.smem_bytes,
            "register_budget_per_cta": emitted.register_budget_per_cta,
        }
        print(f"emitted {model} B={batch}: {len(emitted.source) / 1e3:.0f} KB", flush=True)
    (root / "manifest.json").write_text(json.dumps({
        "model": model,
        "max_seq_len": max_seq,
        "config": dataclasses.asdict(config),
        "weights": sorted(weights),
        "kernels": kernels,
        "compiler_revision": revision(),
    }, indent=2))


def revision() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout

    dirty = git("status", "--porcelain", "--", "compiler", "obelisk").strip()
    return git("rev-parse", "--short", "HEAD").strip() + ("-dirty" if dirty else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--batches", nargs="+", type=int, required=True)
    ap.add_argument("--max-seq-len", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for graph in test_hopper.GRAPHS:
        test_hopper.emit(graph).save(args.out / "tests" / graph)
    for model in args.models:
        if model not in MODELS:
            raise SystemExit(f"Obelisk has no config for {model}; add it to MODELS in {__file__}")
        emit(model, MODELS[model](), args.batches, args.max_seq_len, args.out)


if __name__ == "__main__":
    main()
