# Results

How fast Obelisk decodes each model that it supports, next to other engines.
[Benchmarking](./Benchmarking.md) explains what is measured and why.

All times are the median **time per output token in milliseconds**, so lower is better.
Unless a table says otherwise, prompts have 64 tokens, 1024 tokens are generated greedily in `bf16`, and a median is over 5 repetitions after 2 that are discarded.
MPK starts from prompts of one token and decodes up to the same lengths.
The *memory limit* is the time to read the weights and the caches once at the peak bandwidth of the GPU.

## At a glance

| Model | H100 SXM | B200 |
| --- | --- | --- |
| Qwen3-1.7B | fastest of the engines at every batch size | level with SGLang at batch 1, 2% and 5% behind at 4 and 16 |
| Llama 3.2 1B | fastest at batch 4, MegaKittens is faster at 1, level with vLLM and SGLang at 16 | fastest at every batch size, 29 to 35% less time than SGLang |
| Llama 3.2 3B | timed, but not against other engines | not run |
| Qwen3-8B | not run | not run |

Three things limit what these numbers say:

- **The H100 numbers are of older kernels.** The code that both GPUs share has changed since. The kernels for the H100 compile, but have not run on one.
- **On the B200, Obelisk and the other engines ran on different machines.** The last comparison on a single B200 is of an older Obelisk, and SGLang won it on Qwen3-1.7B ([below](#one-machine-older-obelisk)).
- **Most numbers come from one start of an engine.** Two starts of the same Obelisk kernels differed by up to 3.3%, so read differences of 1 to 3% as a tie.

## Qwen3-1.7B

### H100 SXM, all engines on one machine

27 December 2026.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *1.047* | *1.106* | *1.343* |
| **Obelisk** (`6afb02e`) | **2.083** | **2.148** | **2.586** |
| SGLang 1.0.1 | 2.221 | 2.399 | 2.740 |
| vLLM 0.35.0 | 2.341 | 2.442 | 2.826 |
| MPK | 2.642 | 2.667 | 2.860 |
| PyTorch 2.16, compiled | 2.947 | 3.847 | 6.372 |
| MAX 26.7.0 | 3.477 | 3.713 | 4.279 |

MAX varied by up to 8% around its median between repetitions. This is its second run, because the first varied more.

### B200

27 December 2026, the other engines on one machine and Obelisk on another.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *0.438* | *0.463* | *0.562* |
| **Obelisk**, 3 repetitions after 1 | **1.271** | 1.373 | 1.522 |
| SGLang 1.0.1 | 1.280 | **1.347** | **1.448** |
| vLLM 0.35.0 | 1.493 | 1.698 | 1.933 |
| MPK | 2.109 | 2.114 | 2.548 |
| PyTorch 2.16, compiled | 2.196 | 2.624 | 3.961 |

- On Obelisk's machine, which has a slower CPU, SGLang took 1.583, 1.623 and 1.714 ms. The table has its better result.
- MAX took 10.3 to 13.4 ms, three times as long as on the H100. The cause is unknown and probably lies in our setup, so it is not in the table.

## Llama 3.2 1B

### H100 SXM, all engines on one machine

27 December 2026.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *0.743* | *0.760* | *0.828* |
| **Obelisk** (`6afb02e`) | 1.408 | **1.425** | 1.645 |
| MegaKittens, first version | **1.203** | — | — |
| vLLM 0.35.0 | 1.429 | 1.509 | **1.615** |
| SGLang 1.0.1 | 1.471 | 1.520 | 1.646 |
| PyTorch 2.16, compiled | 1.921 | 2.357 | 3.744 |
| MAX 26.7.0 | 1.430 | 2.256 | 3.259 |

- MegaKittens' kernels are written by hand for this model at batch 1. In a run right beside it, Obelisk took 1.392 ms.
- One repetition of MAX at batch 1 took 1.958 ms.

### B200

27 December 2026, the other engines on one machine and Obelisk on another.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *0.311* | *0.318* | *0.347* |
| **Obelisk**, 3 repetitions after 1 | **0.824** | **0.868** | **0.949** |
| SGLang 1.0.1 | 1.260 | 1.295 | 1.332 |
| PyTorch 2.16, compiled | 1.338 | 1.654 | 2.437 |
| vLLM 0.35.0 | 1.455 | 1.495 | 1.692 |

MAX was not run.

## Llama 3.2 3B

Only Obelisk has been timed, on one H100 SXM on 27 December 2026, with one start of each version.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *1.938* | *1.997* | *2.234* |
| Obelisk `abeb449`, the newer one | 3.373 | 3.678 | 3.841 |
| Obelisk `9ff7017` | 3.419 | 3.416 | 3.982 |

Batch 4 became 8% slower between the two. Whether that is real is open ([Improvements](../Improvements.md#llama-32-3b-at-batch-4)).

## Qwen3-8B

It compiles, but no GPU has run its current kernels, so there is no time to report.

## How Obelisk changed

### On one H100

27 December 2026, on another machine than the comparison with other engines. `9ff7017` and `abeb449` are averages of two starts.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Qwen3-1.7B, `268ac20` | 2.156 | 2.300 | 2.916 |
| Qwen3-1.7B, `9ff7017` | 2.076 | 2.198 | 2.609 |
| Qwen3-1.7B, `abeb449` | 2.028 | 2.251 | 2.599 |
| Llama 3.2 1B, `268ac20` | 1.489 | 1.525 | 1.870 |
| Llama 3.2 1B, `9ff7017` | 1.412 | 1.413 | 1.671 |
| Llama 3.2 1B, `abeb449` | 1.411 | 1.409 | 1.653 |

### One machine, older Obelisk

The first run on a B200, `e42bd14`, was on the machine of the other engines:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Qwen3-1.7B, Obelisk `e42bd14` | 1.862 | 2.101 | 2.717 |
| Qwen3-1.7B, SGLang | 1.280 | 1.347 | 1.448 |
| Llama 3.2 1B, Obelisk `e42bd14` | 1.179 | 1.200 | 1.537 |
| Llama 3.2 1B, SGLang | 1.260 | 1.295 | 1.332 |

### Megakernel or separate kernels

The same Tasks as one megakernel and as one kernel each, on Qwen3-1.7B and one H100 on 25 December 2026, with older kernels than above:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Megakernel | 2.108 | 2.313 | 2.920 |
| Separate kernels | 2.290 | 2.450 | 3.085 |

## Correctness

In every run above of 27 December, Obelisk was fed HuggingFace's text and predicted the next token at every position.
No prediction was beyond the allowed margin.
MPK and MegaKittens passed a weaker check, up to the first difference between the texts.
The output of the other engines is not checked.

## Where the numbers come from

[`decode.toml`](./decode.toml) names the run of each number in the README's graphs, and `bench/plot_results.py` draws them.
The runs themselves are in `bench/results/`, which is not in the repository.
SGLang's times on Obelisk's B200 are not among the saved runs.
