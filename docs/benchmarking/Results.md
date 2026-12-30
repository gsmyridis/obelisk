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
| Qwen3-1.7B | fastest of the engines at every batch size | level with SGLang: 3% less time at batch 1, 1% less at 4 and 16 |
| Llama 3.2 1B | 8% less time than MegaKittens at batch 1; with older kernels fastest at 4, and level with vLLM and SGLang at 16 | fastest at every batch size, 29 to 35% less time than SGLang |
| Llama 3.2 3B | timed, but not against other engines | not run |
| GPT-OSS 20B | fastest at batch 1 and 4; vLLM takes 1 to 3% less time at 16 | timed, but not against other engines |
| Qwen3-8B | not run | not run |

[On a Mac](#on-a-mac), Obelisk is the fastest engine on eight of nine models. On Qwen3 4B, MLX takes 1% less time, and on Qwen3 8B at batch 4 and 8 the two are level.

Three things limit what the numbers of this table say:

- **Most comparisons on an H100 are of older kernels**: all but those of GPT-OSS 20B, and of Llama 3.2 1B with MegaKittens. The kernels of 28 December 2026 take 13 to 19% less time on Qwen3-1.7B, but ran on another H100, without other engines beside them.
- **On the B200, only Obelisk and SGLang on Qwen3-1.7B ran on one machine.** The other numbers come from several.
- **Most numbers come from one start of an engine.** Two starts of the same Obelisk kernels differed by up to 3.3%, so read differences of 1 to 3% as a tie.

## Qwen3-1.7B

### H100 SXM, all engines on one machine

27 December 2026.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *1.047* | *1.106* | *1.343* |
| **Obelisk** (`6afb02e`) | **2.083** | **2.148** | **2.586** |
| *Obelisk, 28 December, another machine* | *1.686* | *1.837* | *2.257* |
| SGLang 1.0.1 | 2.221 | 2.399 | 2.740 |
| vLLM 0.35.0 | 2.341 | 2.442 | 2.826 |
| MPK | 2.642 | 2.667 | 2.860 |
| PyTorch 2.16, compiled | 2.947 | 3.847 | 6.372 |
| MAX 26.7.0 | 3.477 | 3.713 | 4.279 |

On 30 December 2026, Obelisk ran with 256 generated tokens on another H100, without other engines:

| Batch size, prompt | 1, 128 | 16, 128 | 1, 2048 | 16, 2048 |
| --- | --- | --- | --- | --- |
| *Memory limit* | *1.036* | *1.167* | *1.102* | *2.219* |
| Obelisk | 1.615 | 1.941 | 1.714 | 3.413 |

MAX varied by up to 8% around its median between repetitions. The table has its second run, because the first varied more.

### B200

Obelisk and SGLang on one machine on 28 December 2026, the other engines on another one the day before.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| *Memory limit* | *0.438* | *0.463* | *0.562* |
| **Obelisk** | **1.229** | **1.330** | **1.469** |
| SGLang 1.0.1 | 1.270 | 1.344 | 1.484 |
| vLLM 0.35.0 | 1.493 | 1.698 | 1.933 |
| MPK | 2.109 | 2.114 | 2.548 |
| PyTorch 2.16, compiled | 2.196 | 2.624 | 3.961 |

- SGLang's times depend on the machine: 1.280, 1.347 and 1.448 ms on that of the other engines, and 1.583, 1.623 and 1.714 ms on one with a slower CPU. At batch 16 its best time is 1% below Obelisk's.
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
  On 29 December 2026 the two ran again on one machine, another one than above. Obelisk had become faster than it: **1.112 ms** against 1.205. Obelisk predicted what HuggingFace does for all 1088 tokens, except for near-ties, and MegaKittens for the 564 that were compared.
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

The [longer prompts](#llama-32-with-long-prompts) below ran newer kernels. Batch 4 became 8% slower between these two. Whether that is real is open ([Improvements](../Improvements.md#llama-32-3b-at-batch-4)).

## Llama 3.2 with long prompts

Only Obelisk, on one H100 SXM on 29 December 2026, with one start. Prompts have 2048 tokens and 256 are generated, 3 repetitions. All predictions match HuggingFace, except for near-ties.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Llama 3.2 1B | 1.200 | 1.912 | 1.758 |
| Llama 3.2 3B | 2.668 | 3.062 | 4.506 |

Llama 3.2 1B takes longer at batch 4 than at 16, which nobody has explained yet.

## GPT-OSS 20B

### H100 SXM, all engines on one machine

30 December 2026, 256 tokens generated. The weights of the experts have 4 bits in every engine.

| Batch size, prompt | 1, 128 | 4, 128 | 16, 128 | 1, 2048 | 4, 2048 | 16, 2048 |
| --- | --- | --- | --- | --- | --- | --- |
| **Obelisk** | **2.373** | **3.608** | 5.316 | **2.426** | **3.705** | 5.626 |
| *Obelisk, 29 December, another machine* | *2.379* | *4.510* | *13.545* | *2.449* | *5.005* | *14.957* |
| vLLM 0.35.0 | 3.091 | 4.115 | **5.273** | 3.133 | 4.036 | **5.462** |
| SGLang 1.0.1 | 2.950 | 4.122 | 5.544 | 2.993 | 4.154 | 5.890 |

- MAX 26.7.0 does not compile this model for an H100: a constraint in its own kernels fails.
- On 29 December, rows that picked the same expert each read its weights. Now an SM [computes them together](../performance/Choices.md#hopper-rows-with-the-same-expert-are-computed-together).
- The predictions of Obelisk match HuggingFace, except for near-ties: 2275 of 2304 are the same at batch 1, 9096 of 9216 at 4 and 36,408 of 36,864 at 16.

### Before whole rounds of Tasks


Only Obelisk, on 29 December 2026, before [Tasks filled whole rounds](../performance/Choices.md#few-rows-whole-rounds-of-tasks). Prompts have 128 tokens, 256 tokens are generated, and the weights of the experts have 4 bits.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| H100 SXM | 2.380 | 5.840 | 13.420 |
| B200 | 2.107 | 4.380 | 11.972 |

These are medians of a script that calls the compiled model directly, not of the benchmark. Before the last change of the kernels, the benchmark measured 2.535 and 4.777 ms at batch 1 and 4 on the same B200, and the script 2.532 and 4.778.
All predictions were checked against HuggingFace ([Improvements](../Improvements.md#correctness)).
The arithmetic of the experts limits both GPUs, not memory: at batch 1, reading the weights takes 1.115 ms on the H100 and 0.467 on the B200.

## Qwen3-8B

It compiles, but no GPU has run its current kernels, so there is no time to report.

## On a Mac

30 December 2026, on an M4 Max with 32 GPU cores and 36 GB, on mains power.
The [benchmark for Macs](../../bench/mac/README.md) measures the time between tokens over 128 new tokens instead of 1024, with prompts of 64 tokens.
Every engine was started three times, in another order in each round, and a number is the median of all its runs.
Llama, GPT-OSS and Dory 2.0 have their original weights, and the other models the 4-bit weights of `mlx-community`.

### Time per output token

| Model | Batch | Obelisk | MLX | vLLM | llama.cpp | lithos-metal | Memory limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 1B | 1 | **6.56** | 7.24 | 8.35 | 7.65 | 6.91 | 6.40 |
| | 4 | **6.73** | 7.29 | 8.67 | 8.88 | | 6.43 |
| | 8 | **7.39** | 7.58 | 8.97 | 9.54 | | 6.47 |
| Qwen3 8B | 1 | **12.31** | 12.95 | 15.18 | | 15.02 | 11.05 |
| | 4 | 16.59 | 16.67 | 19.16 | | | 11.20 |
| | 8 | 17.37 | 17.30 | 19.83 | | | 11.39 |
| Qwen3 30B-A3B | 1 | **6.86** | 8.24 | 11.42 | | failed | 4.47 |
| | 4 | **15.71** | 18.09 | 21.03 | | | 12.47 |
| | 8 | **23.81** | 25.01 | 29.42 | | | 23.13 |
| GPT-OSS 20B | 1 | **10.55** | 12.34 | 14.61 | 12.23 | | 9.60 |
| | 4 | **19.87** | 22.84 | 25.07 | 22.87 | | 19.50 |
| | 8 | **32.51** | 36.80 | 38.99 | 36.48 | | 32.70 |
| Qwen3.8 27B | 1 | **42.28** | 43.81 | 49.42 | | 47.79 | 37.28 |

Bold is the fastest engine. On Qwen3 8B at batch 4 and 8, Obelisk and MLX are level.

Dory 2.0 4B runs its middle layers several times for each token. NVIDIA recommends 2 of these loops, and the checkpoint is set to 4.
More loops give another text, so only rows with the same number compare.

| Loops | Batch | Obelisk | MLX | llama.cpp | Memory limit |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | **19.82** | 22.58 | 23.26 | 18.70 |
| | 8 | **23.00** | 25.30 | 31.12 | 18.76 |
| 2 | 1 | **28.10** | 32.28 | 33.24 | 26.35 |
| | 4 | **29.43** | 34.13 | 39.10 | 26.39 |
| | 8 | **32.37** | 35.81 | 44.36 | 26.44 |
| 4 | 1 | **45.66** | 51.89 | 54.30 | 41.65 |
| | 8 | **51.94** | 58.02 | 71.66 | 41.80 |

MLX is `mlx-vlm` 0.8.6 here, and llama.cpp is the branch that adds this model. The other engines were not tried.
All three continued the 8 prompts like the reference, up to near-ties.

The other engines on Llama 3.2 1B:

| Batch | SGLang | Ollama | PyTorch, compiled | PyTorch, eager | MAX |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.29 | 7.65 | 7.82 | 8.33 | 8.51 |
| 4 | 8.21 | | 8.85 | 8.79 | 19.85 |
| 8 | 8.42 | | 9.75 | 9.21 | 16.32 |

Ollama runs GPT-OSS only at batch 1 here, because it ends a text that others go on with. In a separate comparison with 48 new tokens it took 12.35 ms per step, llama.cpp 12.36 and Obelisk 10.54.

The memory limit counts the experts of each row, but rows often choose the same ones. So a step with several rows can take less than that limit.

### Against MetalRT

[MetalRT](https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon) is a closed engine whose makers call it the fastest on Macs.
On the same day we timed its release 0.2.1 on three models of 4 bits at batch 1, with 256 new tokens and three starts of each engine.
Its weight files hold the same numbers as those of MLX, which we compared tensor by tensor, and each engine continued all 8 prompts like the reference.

| Model | | Obelisk | MLX | MetalRT |
| --- | --- | --- | --- | --- |
| Qwen3 0.6B | ms per token | **1.84** | 2.03 | 2.14 |
| | tokens per second, median and best | **543**, 549 | 493, 498 | 468, 489 |
| | ms to the first token | 23 | 24 | 31 |
| Qwen3 4B | ms per token | 7.55 | **7.46** | 7.75 |
| | tokens per second, median and best | 132, 134 | **134**, 136 | 129, 133 |
| | ms to the first token | 69 | 107 | 118 |
| Llama 3.2 3B | ms per token | **5.76** | 6.03 | 6.36 |
| | tokens per second, median and best | **174**, 174 | 166, 167 | 157, 159 |
| | ms to the first token | 56 | 97 | 96 |

- **MetalRT's makers report more**: 658, 186 and 184 tokens per second, the best of 5 runs. They used an M4 Max with 64 GB, which Apple sells with 40 GPU cores and a third more bandwidth. MLX also ran faster there, with 552, 170 and 210. Only times from one machine can be compared, and on theirs too MLX was ahead of MetalRT on Llama.
- **A short prompt suits MetalRT best.** With 8 tokens and its own timer it reached 518, 134 and 163 tokens per second here, and read that prompt in 4 ms on Qwen3 0.6B. Its makers do not say how long their prompts were.
- **On Qwen3 4B, MLX reads less.** Qwen's files share a scale among 128 weights, and Obelisk [reads one for every 64](../Improvements.md#scales-for-128-weights).

Other 4-bit engines were left out, such as uzu, which needs a build of its own.

### Time to the first token

In milliseconds, at batch 1 after a pause. The best other engine is in brackets.

| Model | 64 tokens | 512 tokens |
| --- | --- | --- |
| Llama 3.2 1B | 30 (38, llama.cpp and Ollama) | 113 (130, vLLM) |
| Qwen3 8B | 110 (178, MLX) | 673 (813, MLX) |
| Qwen3 30B-A3B | 91 (306, MLX) | 398 (641, MLX) |
| GPT-OSS 20B | 91 (134, llama.cpp) | 432 (585, MLX) |
| Qwen3.8 27B | 341 (566, MLX) | 2381 (2775, vLLM) |
| Dory 2.0 4B, 2 loops | 91 (185, llama.cpp) | 534 (598, MLX) |

With 512 tokens, only MLX, vLLM and lithos-metal took part, and for Dory 2.0 MLX and llama.cpp.
Part of the lead is that Obelisk [keeps the memory of a model](../performance/Choices.md#the-memory-of-a-model-stays-with-the-gpu-between-runs) with the GPU during the pause.
An engine that has just run another prompt starts faster than these numbers say.

### What limits the comparison

- **One Mac.** On other chips the order may be another one.
- **Short runs.** Over 256 tokens and several runs, the steps of Qwen3.8 27B rose from 42.4 ms to between 43 and 57, while macOS reported a normal temperature. The GPU itself took longer, with older kernels too. We do not know why, and did not run other engines that long.
- **Servers.** vLLM, SGLang, MAX, llama.cpp and Ollama are measured through HTTP, the others inside their process.
- **Missing engines.** lithos-metal decodes only one sequence, and does not load the experts of the 4-bit Qwen3 30B-A3B. The [list of engines](../../bench/mac/README.md#the-engines) says what the others cannot do.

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

On 28 December 2026, on a third H100, with [tiles for few rows, early loads, fewer pages and wider last projections](../performance/Choices.md#few-rows-tasks-are-as-wide-as-it-takes).
"Before" is the same code with the old tiles and no early loads, timed on that machine with weights of zero and the next step started early:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Qwen3-1.7B, before | 2.010 | 2.089 | 2.459 |
| Qwen3-1.7B, after | 1.698 | 1.860 | 2.355 |
| Llama 3.2 1B, before | 1.376 | 1.334 | 1.463 |
| Llama 3.2 1B, after | 1.126 | 1.215 | 1.421 |

### On B200s

`e42bd14` ran on the machine of the other engines, the kernels of 27 December on the one with the slower CPU, and those of 28 December beside SGLang.

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Qwen3-1.7B, 27 December | 1.271 | 1.373 | 1.522 |
| Qwen3-1.7B, 28 December | 1.229 | 1.330 | 1.469 |

### One machine, older Obelisk

The first run on a B200, `e42bd14`, was on the machine of the other engines:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Qwen3-1.7B, Obelisk `e42bd14` | 1.862 | 2.101 | 2.717 |
| Qwen3-1.7B, SGLang | 1.280 | 1.347 | 1.448 |
| Llama 3.2 1B, Obelisk `e42bd14` | 1.179 | 1.200 | 1.537 |
| Llama 3.2 1B, SGLang | 1.260 | 1.295 | 1.332 |

### Megakernel or separate kernels

The same Tasks as one megakernel and as one kernel each, on Qwen3-1.7B on 25 December 2026, with older kernels than above.
Each of the three runs was on another H100, with both forms on the same one:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| First run, megakernel | 5.566 | 5.984 | 5.980 |
| First run, separate kernels | 4.787 | 5.069 | 4.846 |
| Second run, megakernel | 2.448 | 2.600 | 3.642 |
| Second run, separate kernels | 2.382 | 2.543 | 3.629 |
| Third run, megakernel | 2.108 | 2.313 | 2.920 |
| Third run, separate kernels | 2.290 | 2.450 | 3.085 |

The kernels of the first run were patched by hand to make them run.
Before the second run, tiles became smaller, reductions were split, and waiting SMs began to pause.
Before the third, Tasks waited once instead of in every stream step, steps became longer, and all warps computed attention.
[Performance Choices](../performance/Choices.md#one-megakernel-instead-of-one-kernel-per-operation) says why we think the first megakernel was the slower form.

## Correctness

In every run above of 27 to 30 December, Obelisk was fed HuggingFace's text and predicted the next token at every position.
No prediction was beyond the allowed margin, except on GPT-OSS 20B: 1 of 2304 at batch 1, 3 of 9216 at 4 and 6 of 36,864 at 16, by a gap of at most 0.81 instead of 0.5. The check allows a few such cases.
MPK and MegaKittens passed a weaker check, up to the first difference between the texts.
The output of the other engines is not checked.

On the Mac all engines had to continue 8 prompts with the text of the reference, up to a near-tie.
The reference is HuggingFace, MLX for the 4-bit weights, or our own PyTorch version of Dory 2.0.
Obelisk did so for all 8, except for GPT-OSS at batch 1. There it continued 7, like MLX, vLLM and llama.cpp, and one of 400 predictions was beyond the allowed margin, by a gap of 0.88 instead of 0.5.

## Where the numbers come from

[`decode.toml`](./decode.toml) names the run of each number in the README's graphs, and `bench/plot_results.py` draws them.
The runs themselves are in `bench/results/`, which is not in the repository.
SGLang's times on the B200 with the slower CPU are not among the saved runs.
