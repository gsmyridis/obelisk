# Decode benchmark

Small-batch LLM decode (batch 1–16, bf16, greedy), the workload that megakernel systems (MPK, Hazy,
ForgeMegakernel) are judged on. `cli.py` runs on the laptop. It sets up a GPU machine, runs the
benchmark there and fetches the results. [METRICS.md](METRICS.md) defines what is measured.

For the GPU of a Mac there is a benchmark of its own, in [mac/](mac/README.md).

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
bench/cli.py run --new-pod --workload context      # the headline table, takes hours
# Several workloads on one machine. They stop when an engine whose output is checked fails.
bench/cli.py run --new-pod --workload gpt-oss llama equal mixed
bench/cli.py run --new-pod --gpu b200 --engines obelisk vllm      # another GPU than in runpod.toml

# The same pod for many runs. Only the first one installs anything.
bench/cli.py run --new-pod --keep-pod --workload smoke
bench/cli.py run --pod last --workload quick       # after each change of the compiler
bench/cli.py run --pod last --terminate-pod        # or: bench/cli.py down last

bench/cli.py report bench/results/RUN_ID           # the tables of a recorded run
```

`check`, `setup` and `run` show the components of the machine in a table, whose statuses change in
place. During an installation the last lines of its output are shown below the table. They go away
when it is over, and stay if it failed.

Every other line is a log line, `[source HH:MM:SS] message` with the brackets in yellow. The source is `bench` for the
tool itself. For output that it passes on it is `cargo`, `compile` or `install`, and for the run
itself `pod`, `host` (with `--host`) or `run` (with `--local`). A line from a pod or host has the time
at which it reached the laptop, up to 15 s after it was printed. In a pipe there are no colours, and
reports are printed as markdown.

`check` exits with 1 if something is missing. `--engines`, `--models` and `--workload` limit what is
checked and installed to what the run needs. A second `setup` installs only what changed.

ssh must know the host key already: connect once by hand to a new `--host`. The commands to one
machine share a connection, which ssh closes a minute after the last one.

### RunPod

`--new-pod` creates the pod in `configs/runpod.toml`, with `RUNPOD_API_KEY` or the key stored by
`runpodctl config`. `HF_TOKEN` is optional, for gated models. It reaches the pod as an environment
variable and is never printed. On any other host, log in to HuggingFace there.

- `--terminate-pod` terminates the pod when the run ends, also after an error or an interrupt. It is
  the default with `--new-pod`. `--keep-pod` leaves the pod running, and is the default with `--pod`
  and for `setup`.
- `--pod POD_ID` uses a kept pod again, and `--pod last` the only one there is. `pods` lists them with
  their price, and `down` terminates one. All of these ignore pods that this tool did not create.
- **A kept pod is billed until it is terminated.** `stopAt` stops it `max_hours` after the start of
  the last command that used it. A stopped pod has lost its disk, so terminate it with `down`.
- An interrupted run on a kept pod goes on there. `stop` ends it, and `fetch` gets its results.

## What is declared where

```
configs/workloads/*.toml    models, batch sizes, lengths, repetitions, rounds
configs/models.toml         the commit of each model that is benchmarked
configs/engines.toml        engines: pinned packages, launch command, options
configs/gpus.toml           GPU profiles: architecture, bandwidth, minimum driver, disk, RAM
configs/dependencies.toml   what a machine needs: check command, version, install command
configs/runpod.toml         the pod
machine/                    laptop: ssh, RunPod, check and install, their display, compiling megakernels,
                            keeping the reference tokens
harness/                    GPU machine: engines, timing, metrics, report
plot_results.py             laptop: draws the graphs of the README from docs/benchmarking/decode.toml
tests/                      run on the laptop, see tests/__init__.py for the command
```

| workload | models | batch sizes | prompt + decode | engines | for |
|---|---|---|---|---|---|
| `decode` | 1.7B, 8B | 1, 4, 16 | 64 + 1024 | all | the setting of MPK, an average over growing contexts |
| `context` | 1.7B, 8B | 1, 4, 16 | 128, 1024, 3072 + 256 | Obelisk, vLLM, SGLang, 3 rounds | the headline table |
| `single` | 1.7B | 1 | 64 + 1024 | all | `decode` for engines that cannot run a batch |
| `quick` | 1.7B | 1, 16 | 128, 2048 + 256 | Obelisk | after each change of the compiler, on a kept pod |
| `smoke` | 1.7B | 1, 4 | 16 + 32 | all | whether everything runs |
| `gpt-oss` | GPT-OSS 20B | 1, 4, 16 | 128, 2048 + 256 | Obelisk, with timelines | the first runs of a mixture of experts |
| `llama` | Llama 3.2 1B, 3B | 1, 4, 16 | 2048 + 256 | Obelisk | comparing them with HuggingFace over a long context |
| `mixed` | 1.7B, GPT-OSS 20B | 16 | 960 on average + 256 | Obelisk, with timelines | sequences of 2048, 1024, 512 and 256 tokens in one batch (issue 30) |
| `equal` | as `mixed` | 16 | 960 + 256 | Obelisk, with timelines | the same number of tokens in equal sequences |

The 1.7B and 8B are Qwen3.

- **Another engine behind an OpenAI-compatible server**: a table in `engines.toml`.
- **Another kind of engine**: a subclass of `Engine` (`harness/measure.py`) in `harness/engines/`, its
  options in `harness/config.py`, and a case in `harness/engines/__init__.py`.
- **Another GPU**: a profile in `gpus.toml`.
- **Another checkpoint for Obelisk**: `MODELS` in `machine/compile_megakernels.py` and its revision in
  `configs/models.toml`. Another architecture also needs its config and its adapter in
  `ARCHITECTURES` of `harness/engines/obelisk_weights.py`.

The repositories of Llama 3.2 are gated: accept the license on HuggingFace and set `HF_TOKEN`. Without
it the setup fails on a machine that is already billed, so leave out the workload `llama` then. MPK's
demo only runs Qwen3, so name the other engines with `--engines` if you ask for Llama with `--models`.

### Several workloads

`--workload` takes several names. The machine is set up once for all of them, and they run in that
order, each with its own directory `results/<run-id>/<workload>/`. Obelisk compares its output with
HuggingFace before it times a batch size. If that fails in one workload, the next ones do not run, and
a new pod is terminated. The predictions are fetched too (`*-b<batch>.json` next to the driver's log),
so the wrong tokens can be studied without a GPU.

### Which engines run GPT-OSS 20B

Read in the source of the pinned versions, unless it says otherwise. vLLM, SGLang and MAX were tried on
an H100. HuggingFace's model has run, for the reference tokens.

| engine | GPT-OSS 20B |
|---|---|
| vLLM 0.35.0, SGLang 1.0.1 | yes, with the published 4-bit weights. `--dtype bfloat16`, which we pass, is the type that both use next to them. SGLang chooses Marlin's kernels for the experts on Hopper and FlashInfer's on Blackwell |
| MAX 26.7.0 | yes, it reads the published 4-bit weights. It converts all experts to `bf16` on the GPU before it multiplies, so it reads more memory per step. On an H100 it fails to compile the model: "constraint failed: Coord is not a value type", in its own `sm90/matmul_kernels.mojo` |
| `torch-eager` | yes, with the weights converted to `bf16` (about 42 GB). It writes the reference tokens |
| `torch-compile` | unknown: the experts are a loop whose work depends on the data |
| MPK, MegaKittens | no, their demos are for one model each |

Milliseconds per token on one H100 on 30 December 2026, for prompts of 128 and 2048 tokens (one start of
each engine, workload `gpt-oss`):

| engine | batch 1 | batch 4 | batch 16 |
|---|---|---|---|
| Obelisk | 2.37 / 2.43 | 3.61 / 3.71 | 5.32 / 5.63 |
| vLLM | 3.09 / 3.13 | 4.12 / 4.04 | 5.27 / 5.46 |
| SGLang | 2.95 / 2.99 | 4.12 / 4.15 | 5.54 / 5.89 |

vLLM is 1 to 3% faster at batch 16. What Obelisk could still do is in
[Improvements](../docs/Improvements.md#mixture-of-experts).

transformers would download kernels for the 4-bit weights when it loads the model, which fails offline.
`harness/engines/finish_torch.sh` removes the package that does so, and transformers converts the
weights instead.

On the machine everything is in `~/obelisk-bench`, except the caches in `~/hf` (or `$HF_HOME`) and
`~/.cache/uv`. Every engine has its own venv, because each pins its own torch and CUDA stack.

### What outlives a pod

The reference tokens of HuggingFace, in `reference/` on the laptop. Generating those of Qwen3-1.7B took
3 min 38 s of the H100 on 2026-12-27, more than everything that was installed and downloaded for that
run of Obelisk (about 1 min). `setup` and `run` fetch them from the first machine that generates them
and upload them to the next ones. If those of all models are there, Obelisk and MPK do not need the
PyTorch venv either.

They are generated again when their inputs change: the revision of the model, the pinned packages of
the first HuggingFace engine in `engines.toml`, their length or `harness/reference_tokens.py`. To force
it, delete `reference/` on the laptop, and use a new machine.

Venvs and checkpoints are installed again on every new pod. Built megakernels are not kept either: Mojo
builds them for the CPU of the machine, and pods have different ones.

## Results

`results/<run-id>/` holds `summary.md`, `metrics.json` with every statistic, a JSON file per (engine,
model, round) with the raw samples and versions, `system.json`, the exact `workload.toml` and `engines.toml`,
`run.log`, the timelines of `obelisk-profile`, and the logs of each worker and server. `log.md` has everything in one file, for finding
out what went wrong and for agents: the component tables, the whole output of the compiler, the
installations and the run, the report, and the logs of the engines (the start and the end of those
over 200 KB). `check`, `setup` and `compile` write the same kind of file to `logs/`. All of them are
written as things happen, so they are also there after a crash.

On the screen the best value of each comparison is bold and green, and the others show their distance
from it. Faint values with a `*` are not comparable (see [METRICS.md](METRICS.md)) and take no part.
From the machine, only the lines that `harness/status.py` marks are shown.

`report` derives the tables from the raw samples
again. It also reads the files of older runs (schema 1), which have only the differential pass, and of schema 2, from before rounds.

## Rules that the harness enforces

- Fresh random prompts on every call, so prefix caches never hit.
- Each response has exactly the requested number of tokens (`min_tokens` + `ignore_eos`).
- The commit of every checkpoint is pinned, and engines cannot reach HuggingFace for another one.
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
- **Tests first.** All megakernels are built at once, those of the tests included. Then
  `obelisk.tests.test_megakernels` runs small graphs on the GPU and compares them with their definition in
  numpy, before any checkpoint is loaded.
- **Correctness gate.** Before a batch size is timed, it must agree with eager HuggingFace
  (`harness/reference_tokens.py`). It is fed sequences that HuggingFace sampled, as long as the longest
  case, and the token that it predicts after every position is compared. A token whose logit is within
  `check_margin` of the best is as good. Wrong output is a failure, not a result.
- **No prefill graph yet.** Prompts are fed token by token. That cancels in the differential TPOT, but
  the time to first token is not comparable with the other engines.
- **The next step starts early**: it is queued with its token still on the GPU, and only then does
  the host read that token. SGLang and MAX do the same.
- **Hopper and Blackwell** (H100, H200, B200). Megakernels are compiled for the GPU in `runpod.toml`,
  or for that of `--gpu`, before the machine is reached. The tool refuses machines with a GPU of
  another architecture, and Mojo versions that differ from `pixi.lock`.

### Where a step loses time

**`obelisk-profile`** is the megakernel with timestamps. It only runs if it is named:

```sh
bench/cli.py run --pod last --workload quick --engines obelisk obelisk-profile
```

For each case it writes the last decode step to `results/<run-id>/timelines/`:

- `*.txt`: how long the SMs computed, waited for input, waited for weights or had no Task, next to the
  time that reading the weights takes at peak bandwidth.
- `*.json.gz`: a trace with a row per SM. Open it in <https://ui.perfetto.dev>.
- `*.npz`: the raw records. `python -m obelisk.timeline FILE.npz` prints the summary again.

Recording costs time, so the TPOT of Obelisk is that of `obelisk`. The difference between the two
engines is what recording costs. [Benchmarking](../docs/benchmarking/Benchmarking.md) says how to read
a timeline.

## MPK

`harness/engines/build_mpk.sh` builds a pinned revision of MPK, and `harness/engines/mpk_driver.py` runs
its own Qwen3 demo up to the launch, so the graph and the grid sizes are upstream's. `mpk` is the demo
for Hopper, and `mpk-blackwell` the one for Blackwell.

- **One patch**: at this revision no Hopper graph can be generated, because a template placeholder is
  missing upstream. The script adds it, and fails if the fix stops applying.
- **A weaker correctness gate** than Obelisk's. The decode loop runs on the GPU, so MPK cannot be fed a
  sequence. It continues the reference prompts freely, by 64 tokens, and each sequence is compared up to
  its first difference, which must be a near-tie.
- **One-token prompts when timed**, so that all sequences of a batch move in step.
  `harness/engines/mpk.py` explains why the differential TPOT still covers the same decode steps.
- **Tuning**: one batched token per sequence was fastest at every batch size on an H100.
  `--split-kv-cache` (via `demo_flags`) crashes there with an illegal memory access.

## MegaKittens

`harness/engines/build_megakittens.sh` builds a pinned revision of the first generation of MegaKittens
(HazyResearch/Megakernels, branch `main`), and `harness/engines/megakittens_driver.py` generates tokens as its
own `generate.py` does.

- **Only Llama 3.2 1B at batch 1.** The kernels of the demo are written for these shapes. Run it with
  `--engines megakittens --workload single --models meta-llama/Llama-3.2-1B-Instruct`.
- **Not the current MegaKittens.** The branch `mk-v2` compiles other graphs, but its kernels need a
  Blackwell GPU.
- **The CPU takes part in every step.** The demo launches its megakernel once per token and computes the
  embedding and the argmax with PyTorch, so its TPOT includes three launches.
- **The same correctness gate as MPK's**: it continues the reference prompts freely.
