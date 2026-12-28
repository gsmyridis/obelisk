"""Runs MPK's own Qwen3 demo as a server for `mpk.py`: one JSON request per line of stdin.

    python mpk_driver.py demo_hopper.py [flags of the demo...]     (cwd: demo/qwen3)

The demo is executed up to the point where it would launch the kernel, so the graph, the
grid sizes and the compiler flags are upstream's. Only the launches are ours.

MPK has no "generate n tokens" argument. A request ends when its text reaches
`max_seq_length`, which is read at run time from what `init_func` was given, so each request
initialises the runtime again, outside the timed region.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

LAUNCH_MARK = "    # g = torch.cuda.CUDAGraph()\n"
KERNEL_DIR = "obelisk_bench_kernel"
META = (
    "step",
    "tokens",
    "input_tokens",
    "output_tokens",
    "num_new_tokens",
    "prompt_lengths",
    "qo_indptr_buffer",
)
KV_META = (
    "paged_kv_indptr_buffer",
    "paged_kv_indices_buffer",
    "paged_kv_last_page_len_buffer",
    "paged_kv_indices_snapshot",
)


def build(demo: Path, flags: list[str]) -> dict:
    """Runs the demo up to the launch and returns its variables."""
    head, mark, _ = demo.read_text().partition(LAUNCH_MARK)
    if not mark:
        raise SystemExit(f"{demo} changed upstream: no line {LAUNCH_MARK.strip()!r}")
    sys.argv = [str(demo), *flags, "--output-dir", KERNEL_DIR]
    sys.path.insert(0, str(demo.resolve().parent))
    import mirage

    mirage.speculative = (
        mirage.mpk.speculative
    )  # the demo still uses the module's old place
    scope: dict = {"__name__": "__main__", "__file__": str(demo)}
    exec(compile(head, str(demo), "exec"), scope)
    return scope


def reset(mpk: Any, max_seq_length: int) -> None:
    """What `PersistentKernel.compile` does after loading the kernel, with another length."""
    meta = [mpk.meta_tensors[k] for k in META]
    meta += [
        mpk.meta_tensors[f"{k}_{g}"] for g in range(len(mpk.kv_groups)) for k in KV_META
    ]
    mpk.finalize_func()
    mpk.init_func(
        [t.data_ptr() for t in meta],
        0,
        mpk.mpi_rank,
        mpk.num_workers,
        mpk.num_local_schedulers,
        mpk.num_remote_schedulers,
        max_seq_length,
        mpk.total_num_requests,
        mpk.eos_token_id,
        mpk.allocate_nvshmem_teams,
        list(mpk._model_tensors),
        [t.data_ptr() for t in mpk._model_tensors.values()],
        str(Path(KERNEL_DIR, f"task_graph_rank{mpk.mpi_rank}.json").resolve()),
        [g.block_size for g in mpk.kv_groups],
        [g.window_size for g in mpk.kv_groups],
    )


def main() -> None:
    """Answers requests until stdin closes."""
    # The demo and the CUDA runtime print to stdout; answers go to a copy that only we have.
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    scope = build(Path(sys.argv[1]), sys.argv[2:])
    import torch

    mpk, tokens, prompt_lengths, step = (
        scope[k] for k in ("mpk", "tokens", "prompt_lengths", "step")
    )
    print("ready", file=answers)
    for line in sys.stdin:
        request = json.loads(line)
        prompts, end = request["prompts"], request["max_seq_length"]
        if len(prompts) != tokens.shape[0] or end > tokens.shape[1]:
            raise SystemExit(
                f"compiled for {tuple(tokens.shape)}, asked for {len(prompts)} x {end}"
            )
        tokens.zero_()
        for r, prompt in enumerate(prompts):
            tokens[r, : len(prompt)] = torch.tensor(prompt, device="cuda")
            prompt_lengths[r] = len(prompt)
        reset(mpk, end)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mpk()
        mpk.wait()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        # The last token is written at end - 1, and the request then stops on step end - 1.
        if any(s != end - 1 for s in step.tolist()):
            raise SystemExit(f"requests stopped at {step.tolist()}, not at {end - 1}")
        out = [tokens[r, len(p) : end].tolist() for r, p in enumerate(prompts)]
        print("result", json.dumps({"elapsed_s": elapsed, "tokens": out}), file=answers)


if __name__ == "__main__":
    main()
