"""Compiles models with Obelisk and writes what the GPU machine needs to run them.

    pixi run python bench/machine/compile_megakernels.py --models MODEL...
        --batches 1 4 16 --max-seq-len 4096 --target hopper --out bench/artifacts

`cli.py` calls it. A megakernel is compiled for one batch size, so each has its own directory:

    <out>/<model>/manifest.json   the hyperparameters and options it was compiled with
    <out>/<model>/b<B>/           the megakernel, as `EmittedMojo.save` writes it
    <out>/<model>/b<B>-profile/   the same with timestamps, if `--profile` is given
    <out>/tests/<graph>/          the small graphs that `obelisk.tests.test_megakernels` runs

Compiling here keeps Rust off the GPU machine: that only runs `mojo build`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from obelisk.compiler import MOJO_TARGETS  # noqa: E402
from obelisk.pipelines.architectures.dory2 import Dory2Config, Dory2ForCausalLM  # noqa: E402
from obelisk.pipelines.architectures.gpt_oss import GptOssConfig, GptOssForCausalLM  # noqa: E402
from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM  # noqa: E402
from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from obelisk.pipelines.architectures.qwen3_5 import (  # noqa: E402
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
)
from obelisk.pipelines.architectures.qwen3_moe import (  # noqa: E402
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)
from obelisk.tests import test_megakernels  # noqa: E402

MODELS = {
    "Qwen/Qwen3-1.7B": Qwen3ForCausalLM(Qwen3Config.qwen3_1_7b()),
    "Qwen/Qwen3-8B": Qwen3ForCausalLM(Qwen3Config.qwen3_8b()),
    "Qwen/Qwen3-0.6B-MLX-4bit": Qwen3ForCausalLM(Qwen3Config.qwen3_0_6b_4bit()),
    "Qwen/Qwen3-4B-MLX-4bit": Qwen3ForCausalLM(Qwen3Config.qwen3_4b_4bit()),
    "mlx-community/Qwen3-8B-4bit": Qwen3ForCausalLM(Qwen3Config.qwen3_8b_4bit()),
    "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit": Qwen3MoeForCausalLM(
        Qwen3MoeConfig.qwen3_30b_a3b_4bit()
    ),
    "mlx-community/Qwen3.8-27B-4bit": Qwen3_5ForCausalLM(
        Qwen3_5Config.qwen3_8_27b_4bit()
    ),
    "meta-llama/Llama-3.2-1B-Instruct": Llama3ForCausalLM(Llama3Config.llama3_2_1b()),
    "meta-llama/Llama-3.2-3B-Instruct": Llama3ForCausalLM(Llama3Config.llama3_2_3b()),
    "mlx-community/Llama-3.2-3B-Instruct-4bit": Llama3ForCausalLM(
        Llama3Config.llama3_2_3b_4bit()
    ),
    "openai/gpt-oss-20b": GptOssForCausalLM(GptOssConfig.gpt_oss_20b()),
    # The number behind @ is that of the loops.
    **{
        f"nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@{loops}": Dory2ForCausalLM(
            Dory2Config.dory2_4b(num_loops=loops)
        )
        for loops in (1, 2, 4)
    },
}


def compile_model(
    model: str,
    batches: list[int],
    max_seq_len: int,
    out: Path,
    *,
    target: str,
    profile: bool,
) -> None:
    """Compiles one model for every batch size into `out`, and with `profile` also a megakernel
    that records when its Tasks run."""
    module = MODELS[model]
    kernels = {}
    for batch in batches:
        print(f"compiling the graph of {model} B={batch} to Mojo", flush=True)
        started = time.monotonic()
        graph = module.trace_decode(batch_size=batch, max_seq_len=max_seq_len)
        emitted = graph.emit_mojo(target=target)
        emitted.save(out / f"b{batch}")
        if profile:
            graph.emit_mojo(target=target, profile=True).save(out / f"b{batch}-profile")
        kernels[str(batch)] = {
            "task_families": emitted.num_task_families,
            "event_families": emitted.num_event_families,
            "smem_bytes": emitted.smem_bytes,
            "register_budget_per_cta": emitted.register_budget_per_cta,
        }
        print(
            f"compiled {model} B={batch} in {time.monotonic() - started:.1f} s: "
            f"{len(emitted.source) / 1e3:.0f} KB of Mojo, "
            f"{emitted.num_task_families} task families",
            flush=True,
        )
    manifest = {
        "model": model,
        "max_seq_len": max_seq_len,
        "target": target,
        "architecture": module.config.architecture,
        "config": dataclasses.asdict(module.config),
        "kernels": kernels,
        "compiler_revision": compiler_revision(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def compiler_revision() -> str:
    """The commit of the working tree, marked if the compiler or front end differs from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout

    dirty = git("status", "--porcelain", "--", "compiler", "obelisk").strip()
    return git("rev-parse", "--short", "HEAD").strip() + ("-dirty" if dirty else "")


def main() -> None:
    """Compiles what the command line names, and the small test graphs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--batches", nargs="+", type=int, required=True)
    parser.add_argument("--max-seq-len", type=int, required=True)
    parser.add_argument("--target", choices=MOJO_TARGETS, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if unknown := [m for m in args.models if m not in MODELS]:
        raise SystemExit(
            f"Obelisk has no config for {unknown}; add it to MODELS in {__file__}"
        )
    for graph in test_megakernels.GRAPHS:
        print(f"compiling the test graph {graph} to Mojo", flush=True)
        test_megakernels.emit(graph, args.target).save(args.out / "tests" / graph)
    for model in args.models:
        compile_model(
            model,
            args.batches,
            args.max_seq_len,
            args.out / model.replace("/", "--"),
            target=args.target,
            profile=args.profile,
        )


if __name__ == "__main__":
    main()
