# Obelisk

Obelisk is a compiler that turns a tensor program into a single GPU program, a **megakernel**.

Normally a model runs as a sequence of kernels, launched one after the other.
Each kernel waits until the previous one has finished on the whole GPU, and hands over its results through main memory.
When the kernels are short, as in generating text for a few users, these gaps are a noticeable part of the time.

A megakernel is launched once and contains all the work, divided into Tasks.
A Task starts as soon as the data that it needs is ready, no matter what the rest of the GPU is doing.
Obelisk plans the tiles, the memory and the dependencies at compile time, and checks in the task graph that no Task reads data too early or waits forever.

It targets NVIDIA Hopper (H100, H200) and Blackwell for data centers (B200), and can compile a whole decode step of Qwen3 (1.7B and 8B) and Llama 3.2 (1B and 3B).
It is a research project: there is no prefill and no server, and the kernels for Blackwell compile but have not run on a GPU yet.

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

On a machine with an H100 or H200, a session builds the program and runs it:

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
uv run --no-project --python 3.12 --with rich python -m unittest discover -s bench/tests -t bench
```

The kernels themselves are tested on an H100, H200 or B200, and the tests are skipped elsewhere:

```sh
python -m unittest obelisk.tests.test_megakernels
```

Before a commit: `cargo fmt`, `cargo clippy --workspace --all-targets` and `ruff check obelisk`.

## Performance

Median time per output token for Qwen3-1.7B on an H100 SXM (3.35 TB/s), with prompts of 64 tokens, 1024 generated tokens, greedy decoding and `bf16`:

| Batch size | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Limit set by the memory bandwidth | 1.047 ms | 1.106 ms | 1.343 ms |
| Obelisk, megakernel | 2.108 ms | 2.313 ms | 2.920 ms |
| Obelisk, the same Tasks as separate kernels | 2.290 ms | 2.450 ms | 3.085 ms |
| vLLM 0.35.0, two runs | 2.288 / 2.366 ms | 2.366 / 2.464 ms | 2.732 / 2.816 ms |
| MPK | 2.676 ms | 2.696 ms | 2.905 ms |

Obelisk and the other engines ran on different machines of the same type, between which vLLM varied by 3 to 4%.
MPK started from prompts of one token and decoded up to the same lengths.
This is one model. Llama 3.2 has not run on a GPU yet.
The time to the first token is not compared, because Obelisk feeds the prompt token by token.
[Benchmarking](docs/benchmarking/Benchmarking.md) explains the method, and [bench/](bench/README.md) runs it.

## Where things are

| Path | Contents |
| --- | --- |
| `obelisk/` | the Python package: modules, tracing, the compiler's interface, the engine |
| `obelisk/mojo/` | the Mojo library that emitted programs import |
| `compiler/dialects/` | the IRs `mkg`, `mkf`, `mks` and `mkt`, with their passes and specifications |
| `compiler/mkgen/` | the generator of Mojo source |
| `compiler/py/` | the Python bindings of the compiler |
| `bench/` | the decode benchmark, and the script that sets up a GPU machine for it |
| `docs/` | explanations, starting at [docs/README.md](docs/README.md) |
| `CONTEXT.md` | the vocabulary |
