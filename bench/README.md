# Decode benchmark

Small-batch LLM decode (batch 1–16, bf16, greedy), the workload that megakernel systems (MPK, Hazy,
ForgeMegakernel) are judged on. `cli.py` runs on the laptop. It sets up a GPU machine, runs the
benchmark there and fetches the results. [METRICS.md](METRICS.md) defines what is measured.

## Commands

The laptop needs [uv](https://docs.astral.sh/uv/) and ssh, and for Obelisk also pixi and cargo.

```sh
# The whole pipeline with a simulated engine: no GPU, no network.
bench/cli.py run --local --engines fake

# A machine that ssh reaches without a password.
bench/cli.py check --host root@203.0.113.7:22      # what is missing; changes nothing
bench/cli.py setup --host root@203.0.113.7:22      # install it, then check again
bench/cli.py run   --host root@203.0.113.7:22      # setup + benchmark + fetch
bench/cli.py fetch --host root@203.0.113.7:22 RUN_ID

# A RunPod pod, created for the run and terminated after it. Costs money.
bench/cli.py run --new-pod --dry-run               # the request and every step; no network, no cost
bench/cli.py run --new-pod --workload smoke        # the shortest real run
bench/cli.py run --new-pod --engines vllm obelisk --models Qwen/Qwen3-1.7B

bench/cli.py report bench/results/RUN_ID           # the tables of a recorded run
```

`check` exits with 1 if something is missing. `--engines`, `--models` and `--workload` limit what is
checked and installed to what the run needs. A second `setup` installs only what changed.

ssh must know the host key already: connect once by hand to a new `--host`.

### RunPod

`--new-pod` creates the pod in `configs/runpod.toml`, with `RUNPOD_API_KEY` or the key stored by
`runpodctl config`. `HF_TOKEN` is optional, for gated models. It reaches the pod as an environment
variable and is never printed. On any other host, log in to HuggingFace there.

- The pod is terminated when the command ends, also after an error or an interrupt.
- `run --keep-pod` and `setup --new-pod` leave it running. Use it again with `--host`, and terminate
  it with `down POD_ID`, which refuses pods that this tool did not create.
- `stopAt` stops the pod after `max_hours` in case the laptop disappears. A stopped pod can still
  bill for its disk, so terminate it with `down`.

## What is declared where

```
configs/workloads/*.toml    models, batch sizes, lengths, repetitions
configs/engines.toml        engines: pinned packages, launch command, options
configs/gpus.toml           GPU profiles: architecture, bandwidth, minimum driver, disk, RAM
configs/dependencies.toml   what a machine needs: check command, version, install command
configs/runpod.toml         the pod
machine/                    laptop: ssh, RunPod, check and install, compiling megakernels
harness/                    GPU machine: engines, timing, metrics, report
tests/                      run on the laptop, see tests/__init__.py for the command
```

- **Another engine behind an OpenAI-compatible server**: a table in `engines.toml`.
- **Another kind of engine**: a subclass of `Engine` (`harness/measure.py`) in `harness/engines/`, its
  options in `harness/config.py`, and a case in `harness/engines/__init__.py`.
- **Another GPU**: a profile in `gpus.toml`.
- **Another Qwen3 checkpoint for Obelisk**: `MODELS` in `machine/compile_megakernels.py`. Another
  architecture also needs its weight conversion in `harness/engines/obelisk_weights.py`.

On the machine everything is in `~/obelisk-bench`, except the caches in `~/hf` (or `$HF_HOME`) and
`~/.cache/uv`. Every engine has its own venv, because each pins its own torch and CUDA stack.

## Results

`results/<run-id>/` holds `summary.md`, `metrics.json` with every statistic, a JSON file per (engine,
model) with the raw samples and versions, `system.json`, the exact `workload.toml` and `engines.toml`,
`run.log`, and the logs of each worker and server. `report` derives the tables from the raw samples
again. It also reads the files of older runs (schema 1), which have only the differential pass.

## Rules that the harness enforces

- Fresh random prompts on every call, so prefix caches never hit.
- Each response has exactly the requested number of tokens (`min_tokens` + `ignore_eos`).
- Warmup repetitions are discarded, so compiles and CUDA graph capture are not timed.
- Every engine runs with its default production settings (CUDA graphs on), bf16, greedy.
- The GPU must be idle before a run, and engines run one at a time.
- An engine that fails is reported as failed and does not stop the others.

## Obelisk

`machine/compile_megakernels.py` compiles one megakernel per (model, batch size) on the laptop, from
the working tree. The GPU machine gets the emitted Mojo and the `obelisk` Python package, whose
`InferenceSession` runs `mojo build` and loads the weights, so it needs no Rust.

- **`obelisk`** launches the megakernel. **`obelisk-separate`** launches the same tiles as one kernel
  per task family, so the difference between the two is what fusion buys.
- **Tests first.** `obelisk.tests.test_hopper` runs small graphs on the GPU and compares them with
  their definition in numpy, before any checkpoint is loaded.
- **Correctness gate.** Before a batch size is timed, it must reproduce the greedy tokens of eager
  HuggingFace (`harness/reference_tokens.py`). Each sequence is compared up to its first difference,
  which must be a near-tie (`check_margin`). Wrong output is a failure, not a result.
- **No prefill graph yet.** Prompts are fed token by token. That cancels in the differential TPOT, but
  the time to first token is not comparable with the other engines.
- **Every step is synchronised**: the host reads each token before it launches the next step.
- **Hopper only** (H100, H200). The tool refuses other GPUs, and Mojo versions that differ from
  `pixi.lock`.

## MPK

`harness/engines/build_mpk.sh` builds a pinned revision of MPK, and `harness/engines/mpk_driver.py` runs
its own Qwen3 demo for Hopper up to the launch, so the graph and the grid sizes are upstream's.

- **One patch**: at this revision no Hopper graph can be generated, because a template placeholder is
  missing upstream. The script adds it, and fails if the fix stops applying.
- **Same correctness gate** as Obelisk, on the same prompts.
- **One-token prompts when timed**, so that all sequences of a batch move in step.
  `harness/engines/mpk.py` explains why the differential TPOT still covers the same decode steps.
- **Tuning**: one batched token per sequence was fastest at every batch size on an H100.
  `--split-kv-cache` (via `demo_flags`) crashes there with an illegal memory access.
