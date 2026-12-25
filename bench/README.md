# Decode benchmark

Small-batch LLM decode (batch 1–16, bf16, greedy), the workload megakernel systems
(MPK, Hazy, ForgeMegakernel) are judged on. Develop on a laptop, measure on a RunPod GPU.

## Workflow

```sh
# 1. On the laptop: exercise the whole pipeline with a simulated engine (no GPU).
cd bench
uv run --no-project --python 3.12 python -m harness.run \
    --config configs/decode.toml --backends fake --local

# 2. Compile the megakernels and show the pod request (no pod, no cost).
uv run launch_runpod.py run --dry-run

# 3. Real run: compile megakernels → create pod → upload → provision venvs → benchmark
#    → fetch → terminate. Uses RUNPOD_API_KEY, or the key stored by `runpodctl config`.
uv run launch_runpod.py gpus                       # confirm the GPU id in configs/decode.toml
uv run launch_runpod.py run                        # everything in the config
uv run launch_runpod.py run --backends vllm obelisk --models Qwen/Qwen3-1.7B   # one cheap comparison
uv run launch_runpod.py run --keep-pod             # debug: pod stays up (stopAt still applies)
uv run launch_runpod.py down <pod-id>
```

Results land in `results/<run-id>/`: `summary.md`, one JSON per (backend, model) with all
raw samples, `system.json`, the exact `config.toml`, the pod's `run.log`, and per-worker /
per-server logs under `logs/`.

`stopAt` stops a pod but does not terminate it, and a stopped pod can still bill for its disk.
If the laptop dies during a run, terminate the pod with `down`.

## Obelisk

`obelisk_emit.py` compiles one megakernel per (model, batch size) on the laptop, from the
working tree. The pod gets the emitted Mojo and the `obelisk` Python package, whose
`InferenceSession` runs `mojo build` and loads the weights, so it needs no Rust. The decode loop
is `harness/backends/obelisk_driver.py`: plain Python, one `model.execute` per token.

- **`obelisk`** launches the megakernel. **`obelisk-separate`** launches the same tiles as one
  kernel per task family, so the difference between the two is what fusion buys.
- **Tests first.** `obelisk.tests.test_hopper` runs small graphs on the GPU and compares them with
  their definition in numpy, before any checkpoint is loaded.
- **Correctness gate.** Before a batch size is timed, it must reproduce the greedy tokens of
  eager HuggingFace (`harness/golden.py`). Each sequence is compared up to its first
  difference, which must be a near-tie (`check_margin`). Wrong output is a failure, not a result.
- **No prefill graph yet.** Prompts are fed token by token. This cancels in TPOT, but T(1) and
  time to first token are not comparable with the other engines.
- **Every step is synchronised**: the host reads each token before it launches the next step.
- **Hopper only** (H100, H200). The launcher refuses other GPUs, and Mojo versions that differ
  from `pixi.lock`.
- Folding the norms into the weights holds them as f32 on the host: about 60 GB of RAM for 8B.

## MPK

`remote/setup_mpk.sh` builds a pinned revision of MPK on the pod, and `harness/backends/mpk_driver.py`
runs its own Qwen3 demo for Hopper up to the launch, so the graph and the grid sizes are upstream's.

- **One patch**: at this revision no Hopper graph can be generated, because a template placeholder
  is missing upstream. The setup script adds it, and fails if the fix stops applying.
- **Same correctness gate** as Obelisk, on the same prompts.
- **One-token prompts when timed.** MPK reads the prompts of a batch one after the other, which
  would leave the sequences at different positions and the batch partly empty. With one-token
  prompts all sequences move in step, and the two runs that are subtracted end at the same
  lengths as everywhere else, so TPOT covers the same decode steps.
- **Tuning**: one batched token per sequence was fastest at every batch size on an H100.
  `--split-kv-cache` (via `demo_flags`) crashes there with an illegal memory access.

## Methodology

**TPOT, measured differentially.** For B fresh prompts, time generating 1 token and N
tokens back to back; `TPOT = (T(N) − T(1)) / (N − 1)`. Prefill, first token and request
overhead cancel. Every backend is timed the same way from the outside, including the
ones with no HTTP server (torch, and later megakernels).

**Fair-play rules the harness enforces:**
- Fresh random prompts on every call, so prefix caches never hit.
- Each response must contain exactly N tokens (`min_tokens` + `ignore_eos`), or the run fails.
- Warmup repetitions are discarded, so compiles and CUDA-graph capture aren't timed.
- Each engine runs at its default production settings (CUDA graphs on), bf16, greedy.
- Every engine gets its own venv. Versions are pinned in the config and recorded in each result.

**Roofline.** At small batch, decode is memory-bound, so the fastest possible step is
`(weight bytes + B · avg_context · KV bytes/token) / peak HBM bandwidth`. Byte counts come
from the checkpoint's safetensors headers and `config.json`. A result's "% of roofline" is
`roofline / measured`. For reference, Hazy's Llama-1B megakernel reached ~78% on H100,
vs ≤50% for vLLM and SGLang.

## Layout

```
launch_runpod.py      laptop: RunPod REST v2 + ssh orchestration (uv script, stdlib only)
obelisk_emit.py       laptop: model → megakernels in artifacts/
configs/decode.toml   workload, pod spec, backends
remote/setup_mpk.sh   builds MPK on the pod (`setup` in the config)
remote/run.sh         pod entry point (install uv → provision → run → write DONE)
harness/              provision, orchestrator, worker, protocol, golden tokens, roofline, report
harness/backends/     openai_server (vLLM, SGLang, MAX), hf_torch (eager, compile), obelisk, mpk, fake
```

## Adding a backend

Write a class with `vocab_size`, `start()`, `stop()`, `describe()`, and
`generate(prompts: list[list[int]], new_tokens) -> GenResult`, which must produce exactly
`new_tokens` tokens per prompt as one batch. Register it in `harness/backends/__init__.py`
and give it a `[backends.<name>]` table. An engine built from source also gets a `setup` script.

To run Obelisk on another model, add its `Qwen3Config` to `MODELS` in `obelisk_emit.py`.
