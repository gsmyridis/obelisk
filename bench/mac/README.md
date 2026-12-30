# Benchmark on a Mac

Compares Obelisk with other engines on the GPU of the Mac that it runs on.
It measures the same thing as the [benchmark for data center GPUs](../README.md): the time per output token with greedy decoding.
Terms are those of [METRICS.md](../METRICS.md).

```sh
cd bench
PYTHONPATH=.:.. envs/runner/bin/python -m mac.run \
    --model meta-llama/Llama-3.2-1B-Instruct --batches 1 4 8 --out results/mac/llama-1b.jsonl
PYTHONPATH=.:.. envs/runner/bin/python -m mac.report results/mac/*.jsonl
```

## What it does

For every batch size there are several **rounds**. In each round every engine is started once, in another order each time. After a start it

1. waits until the Mac is on mains power, not in Low Power Mode, at nominal thermal pressure, and the GPU is idle. On battery it refuses to run.
2. continues 8 prompts with 64 greedy tokens each, and compares them with HuggingFace on an NVIDIA GPU. An engine that lets us give it a text is also asked what it predicts after each of 400 tokens.
3. generates 256 tokens from prompts of 64 tokens, or as many as `--new-tokens` and `--prompt-len` say. It rests before each run, because the GPU slows down when it gets too hot or too little power. The first two runs are thrown away, and the others are recorded. Every run has other prompts, so that no engine finds them in a cache.

Failures are recorded too, with their message. All samples go to the output file, with the versions of the engines and the state of the machine before and after.

## What the columns say

| Column | Meaning |
| --- | --- |
| ms/step | the time between tokens of one run: (last arrival - first arrival) / (tokens - 1). The median over all runs of all rounds |
| p10 to p90 | of the same runs |
| p99 of steps | of the times between two tokens that follow each other. Empty if an engine does not say when each token arrived |
| tok/s | tokens of all rows of the batch in a second |
| GB/s | the bytes that a step has to read, divided by ms/step |
| of limit | GB/s as a share of 387 GB/s, which is what [we could read at best](../../docs/apple/Hardware.md#reading-weights) on an M4 Max with 32 cores |
| TTFT ms | until the first token of a prompt of 64 tokens |
| against Obelisk | how much longer a step takes than Obelisk's in the same round: the middle one of the rounds, and their range |
| tokens agree | prompts whose text is that of HuggingFace up to a near-tie, and then positions with the same prediction up to a near-tie |

A near-tie is a token whose logit is at most 0.5 below the best one.
In a mixture of experts the bytes of a step count the experts of each row, so for several rows they are an upper bound.

## The engines

[engines.toml](engines.toml) says how each is started. All use the `bf16` weights of the same revision, the original MXFP4 weights of GPT-OSS, or the 4-bit weights that `mlx-community` or Qwen published for MLX. Only engines that read these files take part with 4 bits, because other formats of 4 bits are other models. None uses speculative decoding.

| Engine | How it runs | What it cannot do here |
| --- | --- | --- |
| Obelisk | the engine in this repository. It reads prompts in chunks of 512 tokens, or 64 of all sequences at once | |
| lithos-metal | its own engine, without a draft model | only batch 1, not GPT-OSS, and not the 4-bit weights of Qwen3 30B-A3B, whose experts it looks for under other names. Its table of tuned chips has no M4 Max with 32 cores, so it tunes itself at startup |
| MLX | the models of `mlx-lm`, and of `mlx-vlm` for Dory 2.0, with overlapping steps | |
| PyTorch | the models of `transformers` on MPS, eager and with `torch.compile` and a static cache | GPT-OSS: MXFP4 becomes `bf16` on MPS, which needs 40 GB |
| MAX | `max serve` | GPT-OSS: the kernel for grouped experts fails with an error in the size of its grid |
| vLLM | `vllm serve` with the plugin `vllm-metal`, which uses MLX | |
| SGLang | its server with `SGLANG_USE_MLX=1` | GPT-OSS: it does not accept the quantization `mxfp4` with MLX |
| MetalRT | its released library, which is closed source, through its C API. It takes text, so our tokens are turned into text first. Its driver counts that the engine reads as many tokens as we gave it | only batch 1, and only the models that its makers converted. It does not take a text to predict from |
| llama.cpp | `llama-server` with a GGUF file that its own script converted | |
| Ollama | the same GGUF file | does not go on after the end of a text. Batches in which a text ends early are not counted |

Servers are measured from outside, so their times contain HTTP and the conversion to text. That is part of what they are, but it is not the GPU.
Drivers of engines without a server are in [drivers/](drivers/), and [protocol.py](drivers/protocol.py) says how `mac.run` talks to them.

## Installing the engines

Each engine has an environment in `envs/`, which git ignores:

```sh
uv venv envs/runner && uv pip install -p envs/runner/bin/python transformers jinja2 numpy
uv venv envs/mlx && uv pip install -p envs/mlx/bin/python mlx-lm
uv venv envs/mlx-vlm && uv pip install -p envs/mlx-vlm/bin/python \
    "mlx-vlm @ https://github.com/Neywa-Labs/mlx-vlm/archive/ec306b6dc43b2671f1ebe6a5c3aa9ee7de2e1dd6.zip" \
    mlx==0.33.0 transformers==5.27.1
uv venv envs/torch && uv pip install -p envs/torch/bin/python torch transformers accelerate
uv venv envs/max && uv pip install -p envs/max/bin/python modular
```

- **Obelisk** needs `cargo build -p obelisk-py` and the pixi environment.
- **lithos-metal** is cloned to `envs/dl/lithos` and installed into `envs/lithos` with its extra `serve`. The driver packs the weights at the first start.
- **vLLM** and `vllm-metal` go into `envs/vllm`, by the [instructions of the plugin](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/).
- **SGLang** goes into `envs/sglang` from source with the extra `srt_mps`, by [its instructions](https://docs.sglang.io/docs/hardware-platforms/apple_metal).
- **MetalRT** is [release v0.2.1](https://github.com/RunanywhereAI/metalrt-binaries/releases/tag/v0.2.1), unpacked in `envs/metalrt`.
  Its models are `runanywhere/qwen3_0.6B_MLX_4bit`, `runanywhere/qwen3_4B_mlx_4bit` and `runanywhere/Llama_32_3B_4bit` on HuggingFace. Each goes into `envs/metalrt/models/<owner>--<model>`, named after the model of MLX with the same numbers.
  Its license forbids passing the files on and any reverse engineering, so we only time it. Keep the files out of the repository.
- **llama.cpp** and **Ollama** are the released programs, in `envs/llama.cpp` and `envs/ollama`.
- **llama.cpp for Dory 2.0** is the [branch that adds it](https://github.com/ggml-org/llama.cpp/pull/32766), cloned to `envs/llama.cpp-dory2`, at `c7a2009584dce855eb7dece379010e89f1ceb521`:
  `uvx cmake -B build -DCMAKE_BUILD_TYPE=Release && uvx cmake --build build --target llama-server`

Llama.cpp and Ollama read `envs/gguf/<owner>--<model>.gguf`.
`convert_hf_to_gguf.py --outtype bf16` of llama.cpp makes it. For Dory 2.0 it is NVIDIA's own file, from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`, and its name has no number of loops.
Ollama would put our prompts into the chat template of the file and add a token in front, so remove `tokenizer.chat_template` and set `tokenizer.ggml.add_bos_token` to false, with the scripts of `gguf-py`.

Qwen's own 4-bit files share a scale among 128 weights. Obelisk takes one for every 64, so its driver repeats them. The numbers stay the same, but Obelisk reads about 6% more bytes than the others, and the column "GB/s" counts Obelisk's bytes for all engines.

The 4-bit models have no original to compare with, so `python -m mac.mlx_reference MODEL 592`, run in the environment of MLX, makes their reference tokens with MLX.

Dory 2.0 has no implementation in transformers either, so `python -m mac.dory2_reference MODEL 592`, run in the environment of PyTorch, makes its reference tokens with a plain one of ours in `f32`.
Its layers in the middle run several times, and `MODEL@2` is the model with 2 of these loops.
To the benchmark, each number of loops is another model.

The models have to be in the cache of HuggingFace already, because the engines run offline. `reference/` needs the reference tokens of [the other benchmark](../README.md).
