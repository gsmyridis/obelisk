# Obelisk

Obelisk is a compiler that turns a tensor program into a single GPU program, a **megakernel**.

Normally a model runs as a sequence of kernels, launched one after the other.
Each kernel waits until the previous one has finished on the whole GPU, and hands over its results through main memory.
When the kernels are short, as in generating text for a few users, these gaps are a noticeable part of the time.

A megakernel is launched once and contains all the work, divided into Tasks.
A Task starts as soon as the data that it needs is ready, no matter what the rest of the GPU is doing.
Obelisk plans the tiles, the memory and the dependencies at compile time, and checks in the task graph that no Task reads data too early or waits forever.

It targets NVIDIA Hopper (H100, H200) and Blackwell for data centers (B200), and can compile a whole decode step of Qwen3 (1.7B and 8B), Llama 3.2 (1B and 3B) and GPT-OSS 20B, a mixture of experts.
On a Mac with an M3 or later it runs the same models as a [megakernel in Metal](docs/apple/Design.md), and also Qwen3 0.6B, 4B and 8B, Llama 3.2 3B, Qwen3 30B-A3B and Qwen3.8 27B with 4-bit weights, and Dory 2.0 4B, whose middle layers run 1 to 4 times per token.
It is a research project: there is no server, prompts are read in chunks only on a Mac, and only a few models and tile sizes [have run on GPUs](docs/Improvements.md#correctness).

## Example

```python
from obelisk.compiler import Stage
from obelisk.graph import TensorType
from obelisk.nn import SwiGLUBlock

block = SwiGLUBlock(2048, 6144)  # the MLP of one Qwen3-1.7B layer
graph = block.trace(TensorType(block.dtype, ["B", 2048], block.device), name="mlp")

print(graph.to_ir())                           # the traced math
print(graph.compile(Stage.MKF_FUSED).to_ir())  # two fused kernels

emitted = graph.emit_mojo()                    # the megakernel, as Mojo source
print(emitted.num_task_families, "Task families,", emitted.smem_bytes, "bytes of SMEM")
```

The batch size `B` stays symbolic: the emitted program works for any value.
All of this runs without a GPU.

`graph.emit_mojo(target=Target.BLACKWELL)`, with `Target` from `obelisk.compiler`, emits it for a B200 instead of an H100.

On a Mac, or on a machine with an H100 or H200, a session builds the program and runs it. On a B200, compile what `emit_mojo` emitted for Blackwell instead of `graph`:

```python
from obelisk.engine import InferenceSession

session = InferenceSession()
compiled = session.compile(graph)
model = session.init(compiled, weights_registry=weights, dim_sizes={"B": 8})
(y,) = model.execute(x)
```

`weights` maps the name of each parameter to a NumPy array, and `x` is a NumPy array of shape `[8, 2048]`.
NumPy has no `bf16`, so such arrays hold the raw bits as `uint16`.

## The pipeline

```text
Python model
    │  trace
    ▼
   mkg     whole-tensor math, algebraic rewrites
    ▼
   mkf     fused kernels, without loops or tile sizes
    ▼
   mks     the schedule: tiles, Tasks, how finely to wait
    ▼
   mkt     the task graph: Events between SMs, roles and channels inside them
    ▼
  mkgen    GPU instructions, one megakernel
    ▼
Mojo source  ──►  mojo build  ──►  GPU
```

For a Mac, the kernels of `mkf` become Metal source directly.

[The Compiler Pipeline](docs/compiler/Pipeline.md) follows a small program through all of these levels.

## Build and test

You need Rust (the version is pinned in `rust-toolchain.toml`) and [pixi](https://pixi.sh), which installs Python and Mojo.
The pixi environment is set up for Macs with Apple silicon.

```sh
cargo build -p obelisk-py       # the compiler, as a Python extension
pixi run python example.py      # finds the extension in target/
```

Tests that need no GPU:

```sh
cargo test --workspace
pixi run python -m unittest obelisk.tests.test_frontend obelisk.tests.test_engine \
    obelisk.tests.test_emitted_mojo obelisk.tests.test_architectures obelisk.tests.test_timeline
uv run --no-project --python 3.12 --with rich --with numpy python -m unittest discover -s bench/tests -t bench
```

Two mistakes only show when the kernels are assembled: registers that spill, and a register limit that
is ignored. If `OBELISK_PTXAS` names the `ptxas` of CUDA, `test_emitted_mojo` checks for both. There is
no `ptxas` for macOS, but the one for Linux runs in Docker. It is in the PyPI package `nvidia-cuda-nvcc`,
and the variable then names a script such as this one:

```sh
#!/bin/sh
exec docker run --rm --platform linux/amd64 -v "$PWD:/ptx" -w /ptx \
    -v /path/to/folder/of/ptxas:/cuda:ro ubuntu:24.04 /cuda/ptxas "$@"
```

The kernels themselves are tested on an H100, H200 or B200, and the tests are skipped elsewhere:

```sh
python -m unittest obelisk.tests.test_megakernels
```

The kernels for Macs are tested on a Mac with an M3 or later. The two variables let Metal check every access to memory:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 pixi run python -m unittest obelisk.tests.test_metal
```

They need `clang`, which comes with Apple's command line tools.

Before a commit: `cargo fmt`, `cargo clippy --workspace --all-targets` and `ruff check obelisk`.

## Performance

Median time per output token when generating 1024 tokens from prompts of 64, with greedy decoding and `bf16`.
GPT-OSS 20B generates 256 tokens from prompts of 128, and the weights of its experts have 4 bits in every engine.
The dashed line is the limit set by the memory bandwidth: no engine can be faster than reading the weights and the caches once per token.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/decode-h100-dark.svg">
  <img alt="Bar graph of the time per output token on an H100. Obelisk is the fastest engine on Qwen3-1.7B at batch sizes 1, 4 and 16. On Llama 3.2 1B it is the fastest at 1 and 4, and vLLM takes 2% less time at 16. In a separate run, Obelisk takes 8% less time than MegaKittens at batch size 1. On GPT-OSS 20B it is the fastest at 1 and 4, and vLLM takes 1% less time at 16." src="docs/assets/decode-h100-light.svg">
</picture>

The engines in one group of bars ran on the same H100, but each date is another machine, so compare only within a group.
Obelisk's kernels have become faster since 27 December 2026: on another H100, Qwen3-1.7B took 1.686, 1.837 and 2.257 ms the day after.
With prompts of 2048 tokens, vLLM takes 3% less time than Obelisk on GPT-OSS 20B at batch size 16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/decode-b200-dark.svg">
  <img alt="Bar graph of the time per output token on a B200. On Qwen3-1.7B, Obelisk is ahead of SGLang by 1 to 3%, which is about level. On Llama 3.2 1B, Obelisk is the fastest engine at every batch size." src="docs/assets/decode-b200-light.svg">
</picture>

On the B200, Obelisk and SGLang ran on one machine for Qwen3-1.7B, and the other results come from several machines, so differences of a few percent say little.

On an M4 Max, with prompts of 64 tokens and one sequence, in milliseconds per token:

| Model | Obelisk | Best other engine |
| --- | --- | --- |
| Llama 3.2 1B | 6.56 | 6.91, lithos-metal |
| Llama 3.2 3B, 4 bits | 5.76 | 6.03, MLX |
| Qwen3 0.6B, 4 bits | 1.84 | 2.03, MLX |
| Qwen3 4B, 4 bits | 7.55 | 7.46, MLX |
| Qwen3 8B, 4 bits | 12.31 | 12.95, MLX |
| Qwen3 30B-A3B, 4 bits | 6.86 | 8.24, MLX |
| GPT-OSS 20B | 10.55 | 12.23, llama.cpp |
| Qwen3.8 27B, 4 bits | 42.28 | 43.81, MLX |
| Dory 2.0 4B, 2 loops | 28.10 | 32.28, MLX |

[MetalRT](https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon), a closed engine whose makers call it the fastest on Macs, runs three of these models. In median tokens per second on the same Mac:

| Model, 4 bits | Obelisk | MLX | MetalRT |
| --- | --- | --- | --- |
| Qwen3 0.6B | **543** | 493 | 468 |
| Qwen3 4B | 132 | **134** | 129 |
| Llama 3.2 3B | **174** | 166 | 157 |

Its makers report more, on an M4 Max with more memory. [The comparison](docs/benchmarking/Results.md#against-metalrt) says what else differs.

[Results](docs/benchmarking/Results.md) has all numbers, for every supported model, and what limits each comparison.
[Performance Choices](docs/performance/Choices.md) explains why the kernels are built as they are, and [Improvements](docs/Improvements.md#performance) where time is still lost.
The time to the first token is compared only on a Mac, because on NVIDIA GPUs Obelisk feeds the prompt token by token.
[Benchmarking](docs/benchmarking/Benchmarking.md) explains the method, and [bench/](bench/README.md) runs it.

## Where things are

| Path | Contents |
| --- | --- |
| `obelisk/` | the Python package: modules, tracing, the compiler's interface, the engine |
| `obelisk/mojo/` | the Mojo library that emitted programs import |
| `obelisk/metal/` | the Metal library and the engine for Macs |
| `compiler/dialects/` | the IRs `mkg`, `mkf`, `mks` and `mkt`, with their passes and specifications |
| `compiler/mkgen/` | the generator of Mojo and Metal source |
| `compiler/py/` | the Python bindings of the compiler |
| `bench/` | the decode benchmark, and the script that sets up a GPU machine for it |
| `docs/` | explanations, starting at [docs/README.md](docs/README.md) |
| `CONTEXT.md` | the vocabulary |

## License

Obelisk is licensed under the [Apache License 2.0](LICENSE).
