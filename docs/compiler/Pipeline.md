# The Compiler Pipeline

Obelisk turns a graph of whole-tensor operations into one GPU program.
It does so in small steps, through a sequence of intermediate representations (IRs):

```text
mkg  ──►  mkf  ──►  mks  ──►  mkt  ──►  mkgen  ──►  Mojo source
math      kernels   schedule  tasks     GPU instructions
```

This chapter explains why there are several, and follows one small program through all of them.
The dialects have their own chapters: [mkg](./01-mkg/mkg.md), [mkf](./02-mkf/mkf.md), [mks](./03-mks/mks.md), [mkt](./04-mkt/mkt.md) and [mkgen](./05-mkgen/mkgen.md).

## Why several levels?

Suppose we went directly from `y = relu(x @ w)` to GPU code.
A single step would have to decide that the ReLU can run on the result of the product before it is stored, how large the tiles are, which processor computes which tile, what waits for what, and which instruction copies a tile.
These questions depend on each other in one direction only.
Whether the ReLU can be fused does not depend on the tile size, but the best tile size depends on what was fused.

So we answer them one at a time, and give each question an IR in which it is easy to ask.
Two rules keep this honest:

- **A lowering only discards information.** Each step replaces a freedom by a choice. Once the choice is made, the alternatives are gone.
- **No step has to rediscover what an earlier one knew.** If a pass needs to know that a loop nest is a matrix product, it runs while there still is a matrix product, not after.

Reading the pipeline from the top, the IR gets longer and less free.
Reading it from the bottom, it gets more general: one graph in `mkg` stands for all kernels that compute it, and one kernel in `mkf` stands for all its schedules.

| Level   | What it decides                                        | What is gone afterwards                          |
| ------- | ------------------------------------------------------ | ------------------------------------------------ |
| `mkg`   | which math is computed, up to explicit rewrites        | the way the program was written                   |
| `mkf`   | which operations share a kernel                        | the tensors between fused operations             |
| `mks`   | tile sizes, what runs in parallel, how finely to wait  | the freedom to walk the iteration space differently |
| `mkt`   | Tasks, Events, buffers, roles, channels                | values: from here on there is memory             |
| `mkgen` | the instructions, and which SM runs which Task         | independence from the GPU                        |

The first two levels know nothing about GPUs.
In `mks`, numbers that were chosen for a GPU enter, but the IR and its checks mean the same on any GPU.
Only `mkgen` knows instructions.

For a Mac, the path ends after `mkf`: its kernels become Metal source directly. [Compiling for a Mac](../apple/Design.md) says why.

## The program

Our example is a multilayer perceptron with two layers:

```python
class MLP(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        self.up = Linear(4096, 4096)
        self.down = Linear(4096, 4096)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.relu(self.up(x)))
```

The input `x` has shape `[B, 4096]`, where the batch size `B` is unknown until the program runs.

The IR below is what the compiler prints.
Only the names of values are changed, and source locations and repeated types are left out.

## `mkg`: what is computed

```mlir
mkg.graph @mlp {
  ^entry(x: mkg.tensor <[B, 4096], bf16, gpu:0>,
         w1: mkg.tensor <[4096, 4096], bf16, gpu:0>,
         w2: mkg.tensor <[4096, 4096], bf16, gpu:0>):
    h = mkg.matmul (x, w1) : (...) -> (mkg.tensor <[B, 4096], bf16, gpu:0>);
    r = mkg.relu (h) : mkg.tensor <[B, 4096], bf16, gpu:0>;
    y = mkg.matmul (r, w2) : (...) -> (mkg.tensor <[B, 4096], bf16, gpu:0>);
    mkg.output (y)
}
```

Three operations on whole tensors.
Nothing says how they are computed, or that a GPU has several processors.

This is the level for **algebraic rewrites**: identities such as `(x * g) @ w = x @ (g * w)`, which hold for real numbers but round differently in floating point.
They are explicit steps, each with a switch, so that a change in the numbers is always a decision.
Our MLP offers nothing to rewrite.
[AlgebraicRewrites](./01-mkg/AlgebraicRewrites.md) works through a program that does.

**Decided:** the math, its element types, and where each value is rounded.
**Still open:** everything else.

## `mkf`: what runs together

First, every operation becomes a kernel of its own.
A **kernel** is a set of operations that share one iteration space.
The product `h = x @ w1` becomes:

```mlir
h = mkf.kernel (x, w1) [in_accesses: [[d0, d2], [d2, d1]], out_accesses: [[d0, d1]]] {
  ^body(a: mkf.field <{d0, d2}, bf16>, b: mkf.field <{d1, d2}, bf16>):
    acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
    out = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
    mkf.yield (out)
}
```

The names of the axes now carry the meaning that the shapes only hinted at.
`d2` is summed over, and `d0` and `d1` survive.
The accumulator in `f32`, and the rounding to `bf16`, have become visible.

Then comes fusion.
Run as written, the ReLU would read `h` from HBM, change it and write it back.
At `B = 128` that is 1 MB in each direction, for an operation that takes a single instruction per element.
Since the ReLU needs each element of `h` only at the position where it is produced, it can move into the kernel of the product:

```mlir
r = mkf.kernel (x, w1) [in_accesses: [[d0, d2], [d2, d1]], out_accesses: [[d0, d1]]] {
  ^body(a: mkf.field <{d0, d2}, bf16>, b: mkf.field <{d1, d2}, bf16>):
    acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
    h   = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
    out = mkf.relu (h) : mkf.field <{d0, d1}, bf16>;
    mkf.yield (out)
}
y = mkf.kernel (r, w2) [in_accesses: [[d0, d2], [d2, d1]], out_accesses: [[d0, d1]]] {
  ^body(a: mkf.field <{d0, d2}, bf16>, b: mkf.field <{d1, d2}, bf16>):
    acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
    out = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
    mkf.yield (out)
}
```

Three kernels became two, and `h` never reaches HBM.

The second product stays separate.
Each element of `y` needs a whole row of `r`, so no element of `y` can start from a single element of `r`.

**Decided:** which values live only inside a kernel (`h`), and which cross HBM (`r`).
**Still open:** the order in which the iteration space is walked. There is still no loop.

## `mks`: how it is cut

An iteration space of `B x 4096 x 4096` points does not fit on one SM, so it is cut into tiles.
The schedule is attached to the kernel, whose body does not change at all.
Here is the second kernel:

```mlir
y = mkf.kernel (r, w2) [in_accesses: [[d0, d2], [d2, d1]], out_accesses: [[d0, d1]],
    schedule: mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64],
                            wait = {in 0: stream_step}>] { ... }
```

- **`grid`:** the output is cut into tiles of `128 x 128`. Each is a **Task**, and Tasks run in parallel.
- **`stream`:** one Task walks along the summed axis in steps of 64, which makes 64 steps.
- **`wait`:** the Task does not wait for its whole row of `r`. It waits before each step, only for the piece that the step reads.

The last point is where the two kernels meet.
A Task of the first kernel writes 128 columns of `r`, and a step of the second reads 64 of them.
So one finished Task enables two steps, and the compiler derives this from the tile sizes alone.

The derivation must hold for every `B`, since nobody knows `B` yet.
A schedule whose counts would depend on it is rejected here.

**Decided:** the size and number of Tasks, what each reads and writes, and what it waits for.
**Still open:** who does the waiting, where the tiles are kept, and when they are loaded.

## `mkt`: tasks and events

Now the values become memory.
Until here `r` was a mathematical value, which nobody can overwrite.
Now it is a buffer, and somebody has to make sure that it is written before it is read.
`mkt` does this in two stages.

### Between SMs

In the first stage, each kernel becomes a family of Tasks, and each edge between kernels a family of **Events**, counters that a Task advances and others wait for:

```mlir
mkt.graph @mlp <inputs = 3> {
  ^entry(x: mkt.gbuffer <[B, 4096], bf16, gpu:0>, w1: ..., w2: ..., y: ...):
    r  = mkt.alloca : mkt.gbuffer <[B, 4096], bf16, gpu:0>;
    ev = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 32]>;

    mkt.tasks @task_0 (x, w1, r, ev) <grid = [cdiv(B, 128), 32]> {
      ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev):
        zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;
        acc = mkt.for (zero) <bound = 64> {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            ta = mkt.load_tile (x,  ti, k) <offset = [c0 * 128, c1 * 64]> : mkt.tile <[128, 64], bf16>;
            tb = mkt.load_tile (w1, k, tj) <offset = [c0 * 64, c1 * 128]> : mkt.tile <[64, 128], bf16>;
            a_nxt = mkt.mma (ta, tb, a_cur) : mkt.tile <[128, 128], f32>;
            mkt.yield (a_nxt)
        };
        h   = mkt.tile_cast (acc) : mkt.tile <[128, 128], bf16>;
        out = mkt.tile_relu (h) : mkt.tile <[128, 128], bf16>;
        mkt.store_tile (out, r, ti, tj) <offset = [c0 * 128, c1 * 128]>;
        mkt.event_signal (ev, ti, tj) <coord = [c0 / 1, c1 / 1]>;
        mkt.yield ()
    };
    mkt.tasks @task_1 (r, ev, w2, y) <grid = [cdiv(B, 128), 32]> { ... }
}
```

`cdiv(B, 128)` is `B / 128` rounded up.
For `B = 300` there are 3 rows of 32 Tasks, and the last row is mostly padding, which a load fills with zeros.

The loop of `@task_1` begins with

```mlir
mkt.event_wait (ev, ti, k) <coord = [c0 / 1, c1 / 2]>;
```

Step `k` waits for Event `(ti, k / 2)`: two steps per Event, as we said above.

This is the first level with loops.
It is also the last one where a Task is a single sequence of actions, so it is the right place to check that every read comes after the write it depends on, and that no Task waits for something that never happens.

### Inside an SM

In the second stage, the sequence is divided among warps with different jobs, the **roles**.
A Task that loads, then multiplies, then stores leaves two of its three units idle at any time.
Roles let all of them run at once:

```mlir
tx_a, rx_a     = mkt.channel : (mkt.tx <4, [128, 64], bf16>,  mkt.rx <4, [128, 64], bf16>);
tx_b, rx_b     = mkt.channel : (mkt.tx <4, [64, 128], bf16>,  mkt.rx <4, [64, 128], bf16>);
tx_out, rx_out = mkt.channel : (mkt.tx <1, [128, 128], bf16>, mkt.rx <1, [128, 128], bf16>);

mkt.role @loader   (x, ti, w1, tj, tx_a, tx_b) <kind = loader,   warps = 1, regs = 40>  { ... };
mkt.role @consumer (rx_a, rx_b, tx_out)        <kind = consumer, warps = 8, regs = 232> { ... };
mkt.role @storer   (r, ti, tj, ev, rx_out)     <kind = storer,   warps = 1, regs = 40>  { ... };
```

A **channel** is a queue of tiles in SMEM with a fixed number of slots.
It is the only thing that two roles share.
The loader's loop shows how loading and waiting have come apart:

```mlir
^loop(k: mkt.coord):
  pa = mkt.ch_acquire (tx_a) : mkt.page <[128, 64], bf16>;
  pa_full, tok = mkt.load_async (x, pa, ti, k) <offset = [c0 * 128, c1 * 64]> : (mkt.page <[128, 64], bf16>, mkt.token);
  mkt.ch_push_async (tx_a, pa_full, tok);
  ...
```

The loader takes a free slot, starts a copy, and hands the slot on before the copy has finished.
The **token** stands for the unfinished copy.
Whoever redeems it has to wait, and here that is the consumer.

**Decided:** the number of warps of each role, how far ahead tiles are loaded, and who waits for whom.
**Still open:** the instructions, and which SM runs which Task.

## `mkgen`: the program

The last step knows the GPU.
A channel becomes a ring of slots in SMEM with two barriers per slot, `mma` becomes a tensor core instruction, and `load_async` becomes a request to the copy engine.
This is the loader's step again, in the Mojo source that comes out for `@task_1`, slightly shortened:

```mojo
for k in range(64):
    if ti != prev_ti and k % 2 == 0:
        event_wait_acquire(events, ti * 32 + (k // 2), UInt32(1))
    mbars[4 + a_stage].wait(a_phase)                      # a free slot
    mbars[0 + a_stage].expect_bytes(16384)                # what will arrive in it
    tma_a.async_copy(smem_a, mbars[0 + a_stage], (k * 64, ti * 128))
    a_stage += 1
    ...
```

Compare it with the schedule that we started from.
`k // 2` is the ratio of two tile sizes, `ti * 32` the width of the grid, `UInt32(1)` the trigger count.
All of it was derived at compile time, and the GPU looks nothing up.

The whole program uses 160 KB of SMEM, 384 threads per SM and 64,512 of the 65,536 registers.
These numbers are checked before any source is written.

[mkgen](./05-mkgen/mkgen.md) explains this step in full.

## What the example leaves out

- **Rewrites and derived weights.** With a normalization in front of the product, the first level has real work to do. See [Frontend](../frontend/Frontend.md) and [AlgebraicRewrites](./01-mkg/AlgebraicRewrites.md).
- **Operations that are not kernels.** Looking up an embedding, attention over a cache (fused with the steps that prepare the new token), and taking the largest logit have no iteration space of the simple kind that `mkf` describes. They pass through `mkf` as they are and become one Task family each.
- **Small batches.** With one row of tiles there can be fewer Tasks than SMs. A pass on the task graph then shares the sum of a Task among several SMs and adds a Task that merges the parts. [mkgen](./05-mkgen/mkgen.md) explains why and how.
- **Reuse of buffers.** Every intermediate tensor has its own buffer today. Sharing them safely, with Events that protect old contents until the last reader is done, is planned inside `mkt`.
- **Searching for a schedule.** Tile sizes come from a fixed rule today: small tiles for a small, known batch and larger ones otherwise. An autotuner is planned.

## Why verify at every level?

After each step the compiler checks the IR.
This costs little, and it narrows down the search when something goes wrong: the first level that fails names the step that broke it.

More important, each property is checked where it is easiest to state.
That shapes agree is a question for `mkg`.
That Tasks write disjoint tiles is a question for `mks`.
That nothing deadlocks is a question for `mkt`.
In the generated code, all three would be hidden behind address arithmetic.
