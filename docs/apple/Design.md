# Compiling for a Mac

Obelisk was built for NVIDIA GPUs, where it turns a whole model into one program that stays on the GPU.
It does the same on a Mac, but gets there on a shorter path and with a much simpler program.
This document explains how, and why the result is correct.
[The GPU of a Mac](./Hardware.md) has the measurements behind it.

## Where the path divides

```text
Python model ─► mkg ─► mkf ─┬─► mks ─► mkt ─► mkgen ─► Mojo      (NVIDIA)
                            │
                            └─► Metal kernels and a program      (Mac)
```

The first two levels say what is computed and which operations share a kernel.
That does not depend on the GPU, and both paths use the same graphs, rewrites and fusions.

The next two levels plan how data moves on an NVIDIA GPU: which page of SMEM holds which tile, which warps load and which multiply, and which Event a Task waits for.
A Mac has no use for this plan.
Its caches fill themselves, there is no engine to load pages in the background, and we let all cores wait for each other instead of planning which Task needs which.
If we took the path through `mkt`, we would first add pages, roles and Events, and then have to find the products again behind them.
That would break the first rule of the pipeline, that no step has to rediscover what an earlier one knew.
So the Mac leaves at the last level that only says what is computed.

What it does need is small: a cost model that chooses the sizes of tasks, an order in which weights are stored, and a check that no two kernels race.
None of this is shared with the other path, which is why its kernels are the same as before, byte for byte.

## What is emitted

The compiler emits two things: Metal source with one function for each *different* kernel, and a list of stages.
A stage is a kernel, the buffers that it gets, and whether it has to wait until all stages before it are done.
The 16 layers of a model share their functions and differ in the buffers.

The same list can run in two ways:

- **As a megakernel**, which is the default. One dispatch gives every core one threadgroup, and all of them go through the whole list. Where a stage waits, the cores wait for each other.
- **As separate dispatches**, with a barrier where a stage waits. This is what the megakernel is measured against, and what the engine falls back to.

Metal source is compiled when the graph is loaded, on the machine that runs it.
Symbolic sizes are known by then, so they become constants of the source, and no kernel reads a shape at run time.

Attention, recurrences, the argmax and the decoding of 4-bit weights do not depend on the graph.
They are a library, written by hand, that emitted kernels call.
We chose Metal's own language over Mojo because every choice that matters here (the memory order of an atomic, which buffers a barrier covers, how a loop is unrolled) is one that Metal's documents define and its validation tools check.

## How a product is computed

Take `y = x @ W`, where `W` has 2048 rows and 8192 columns.
There are 8192 outputs, and a *task* computes a few of them:

```text
task t:  for each step k, in all 32 lanes at once:
             load 4 numbers of x, and 4 of each of the columns 4t .. 4t+3 of W
             multiply and add them to 4 sums
         add up the sums of the lanes, apply the epilogue, store 4 outputs
```

SIMD group `s` of `S` runs the tasks `s`, `s + S`, `s + 2S` and so on.
This takes no atomic operations and works for any number of cores.

Three choices make it fast:

- **The weights are stored transposed.** The graph has them as `[in, out]`, but a task reads along `in`, and memory is fastest when a SIMD group reads one stretch of it. They are reordered once, while they are loaded.
- **The sizes of tasks come from what limits the step.** For a small batch that is memory, so enough loads have to be on their way. With more rows or 4-bit weights each load needs more registers, so tasks become smaller. The table of measurements is in the code of the scheduler.
- **What the rows of a batch share is read once.** A task computes up to 8 rows at a time.

Norms, activations, biases and gathered experts are fused into this loop, as on the other path.

### When arithmetic is the limit

The loop above is made for a step that waits for memory.
With 4-bit weights and several rows, or with a chunk of a prompt, the GPU has to compute more than it has to read.
A task then computes a *tile*, 8 rows and 8 columns together:

```text
task t:  for each block of 64 weights along the summed axis:
             decode the block for 8 columns, as whole numbers
             multiply it with 8 rows of x, as 8 x 8 matrices
             multiply the sums by the scale of the block
         apply the epilogue, store 64 outputs
```

Each weight is decoded once for 8 rows.
What does not involve the weights, such as a norm, is split off into kernels in front, because every task would repeat it.

A kernel with few outputs has too few tiles for all SIMD groups, so several of them share the summed axis.
A chunk has so many rows that several SIMD groups use the same decoded weights, which they put into the memory of their threadgroup.

The scheduler chooses between these from the number of rows, the type of the weights and the number of outputs.

## How a prompt is read

A prompt could go through the graph for single tokens, but then each token reads all weights.
So the same model is traced a second time with a chunk of tokens as its rows, 512 or 64 of them.
This graph shares weights and caches with the other one.
With 512 tokens it fills the caches of one sequence of the batch, and with 64 those of all sequences at once, because 64 rows alone do not keep the GPU busy.
In both cases row `r` belongs to sequence `r / (tokens per sequence)`. A step is the case with one token for each.
The host fills the last chunk up with copies of the last token.

In a mixture of experts, the rows of a chunk choose different experts, and a product of matrices needs rows with the same one.
A kernel in front sorts them:

```text
y[row, choice, :] = x[row, :] @ W[experts[row, choice]]        as the graph says it

y[rows[i], choices[i], :] = x[rows[i], :] @ W[expert of i]     over the sorted places i
```

Eight or sixteen places in a row have the same expert, so they are a tile.
A step with several sequences is sorted as well. Its places are too few for tiles, but tasks with the same expert then follow each other and find it in the cache.
This is a rewrite of the access maps of the fused kernel. It does not have to find a pattern again, because the map says that the weights are indexed by a tensor.

A graph for chunks runs as separate dispatches.
SIMD groups that share decoded weights wait for each other at a barrier of their threadgroup, so each task needs a threadgroup of its own, and a megakernel has only one on each core.

## Why it is correct

### No races

Two stages are ordered only by a wait in between.
The compiler lets a stage wait if it reads what an earlier one wrote, or writes what an earlier one read or wrote, and no wait is between them yet.

A second function, which does not know how waits were placed, then checks the result.
It goes through the list once and looks at every pair of conflicting accesses that are next to each other.
If each such pair has a wait in between, so has every other pair.
It treats buffers as wholes, so its answer holds for all sizes of the graph.
It also holds for both ways to run the list.

### What one core writes, the others see

Two cores do not see each other's writes by themselves.
Three things together make them visible in a megakernel, and Metal's memory model defines all of them.
Kernels write their results through `coherent(device)` pointers.
A fence follows the last write of a stage, before the core says that it has arrived.
Another fence comes after the wait, before the first read of the next stage.

### It always ends

As separate dispatches, a barrier waits for what was issued before it, and that waits for nothing that comes later.
So a step finishes however the GPU schedules it.

A megakernel needs more than that: its cores wait for each other in a loop, and Metal does not promise that all of them run at the same time.
They did in everything we tried, also while another program kept the GPU busy, but that is a measurement and not a proof.
So the loop is bounded.
A core that has looked a million times gives up, and never arrives at the next wait, so the others give up there.
Steps that were already started see this and do nothing.
The engine then raises an error, instead of returning tokens that may be wrong, and launches separate dispatches from then on.

Our [fifth design criterion](../../CLAUDE.md) asks for a proof of progress.
What holds here is weaker: every step ends, and it either has the right result or says that it has none.
We accept that on a Mac because of what it [gains](../performance/Choices.md#a-megakernel-also-on-a-mac), and because the way without waits is always there.

### The next step starts early

The host starts a step before it has read the tokens of the one before.
Both are in one queue, and Metal itself orders command buffers that touch the same caches and results.
Only weights are exempt from this tracking, because no step writes to them.
Each running step has inputs and outputs of its own, so the host never writes to memory that a running step reads.

## Why all cores wait together

On an NVIDIA GPU, a Task waits for the few Tasks that it needs, through Events.
Here all cores wait until all others have arrived.
That is simpler, and it needs neither an analysis of Tasks nor a plan of Events.
It costs little because the stages of a step form a chain with hardly any branches, and because the tasks of a stage are equal and spread evenly over the cores.

A program is data: the list of stages is in a buffer, and a `switch` picks the kernel.
This is a branch on the fast path, which our sixth criterion forbids.
It is taken once for each stage, about a hundred times in a step, and depends on nothing that a user can change.
In return the source has one copy of each kernel, however many layers there are, and so compiles in a fraction of a second.

## Which design criteria this touches

| Criterion | On a Mac |
| --- | --- |
| 1. No raising | The path leaves before any structure is lost. |
| 2. Semantics apart from schedule | Schedules change the order of sums and nothing else. Metal's fast math is off, and fused multiply-adds are written out. |
| 3. Explicit asynchrony | Waits are listed in the plan. Loads have no tokens, because caches do them. |
| 4. Isolated roles | There are none. |
| 5. Provable safety and progress | Freedom from races is proven. Progress is proven for separate dispatches. A megakernel always ends, but may end with an error. |
| 6. Static fast path | Sizes are constants. The choice of experts is an index into the weights, not a branch. A megakernel branches once for each stage. |
| 7. Not locked to the hardware | The target is locked, on purpose. What is shared with others ends at `mkf`. |
| 8. Measurable | The sizes of tasks are numbers in one table. The time of each kernel can be recorded, and a megakernel can be compared with its separate kernels. |

## What is missing

- Of a sequence with a recurrence, no token can be run again, because the state that it changed is gone. After an error, such a sequence has to start from its prompt.
- After a pause of a few seconds, macOS takes the weights out of the GPU's reach, and the next prompt waits until they are back. We found no way to prevent it.
- Buffers between dispatches are not reused. For a decode step they are small.
- Only Macs with an M3 or later are supported, and only an M4 Max has run it.
- The tables behind the cost model come from that one machine. A GPU with fewer cores may want other sizes.
