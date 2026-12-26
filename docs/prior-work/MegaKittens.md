# MegaKittens

`MegaKittens` is a thin compiler over a 'smart' runtime, that targets specifically NVIDIA Blackwell GPUs.

## Frontend

`MegaKittens` decorates a function with `@megakittens.compile(...)`, which runs as a `torch.compile` backend.
`TorchDynamo` traces the `Python`, and `aot_autograd` produces an `FXGraph` of `ATen` operators and custom ops.

This graph is then parsed, and each operator is mapped to predefined instruction types (`IType`s) through a lookup table.

The pre-defined `IType`s include element-wise unary and binary operations, RMSNorm, attention, reductions and copies.
There are also model-specific hand-fused `IType`s for `Llama-1B` and `Llama-70B`, exposed to `PyTorch` as a custom operator.
An operator without a corresponding `IType` cannot be compiled.

The resulting graph has one `Node` per operator.
A `Node` holds its `IType`, its input nodes, and the exact half-open slice of each backing tensor it reads and writes to.
This DAG is then cleaned up (different passes) to, remove dead nodes, fold view operations (slice, reshapes, transposes, etc.) and validate.

## 1. Decomposition

An `IType` has two halves.
A `Python` half declares its tile shape, how an operator splits into instructions, and which tensor region each instruction reads and writes (footprints).
The `CUDA` half is a `ThunderKittens` struct that implements one hook per warp role (controller, loader, launcher, consumer, storer).

Because the tile shape belongs to the `IType`, the compiler never chooses how finely to split an operator.
Changing it means writing or configuring a different `IType`.

## 2. Dependency Tracking

The scheduler places all instructions in a flat list in graph (maybe topological?) order.
For each instruction it computes which producer instructions wrote a region overlapping what it reads.
Each distinct (producer node, set of producer instructions) becomes one barrier, a 32-bit counter in global memory with a **target count**.
If four consumer instructions all need the same eight producers, they share one barrier with target 8.

WHY?
An instruction can wait on up to 16 barriers and arrive on up to 8.
That is the key different from MPK dynamic's one-event rule: joins, forks and mismatched tile sizes need no special handling.
A consumer just lists every barrier it needs.

`MegaKittens` also plans memory.
`assign_tensors` reuses a buffer once every reader of its old content has finished.
The first writer of the new contents then waits on a reuse barrier that those readers arrive on.
This orders write-after-read, which would otherwise corrupt data that is still being read.

## 3. Scheduling

`MegaKittens` does not use a cost model.
The flat list of instructions is padded with no-op instructions so that each operator starts on a cluster boundary when `cluster_size` is 2, which keeps a pair of SMs on the same `IType` (Blackwell has cluster size 2, and 2 SMs can communicate without going through global memory).

Then, the schedule can be either static or dynamic:

- **Static**: Instruction `i` goes to SM `i mod N`, in wave `i // N`. Each SM's list is in increasing instruction order.
- **Dynamic (Global work queue)**: The kernel is launched with one block per instruction.
  Each resident block starts at its own index, then uses Blackwell's Cluster Launch Control to cancel a block that hasn't started yet and take its index.
  This is first-come work stealing done by hardware, with no SMs set aside for scheduling.

## 4. Execution

The SMEM of each SM is divided in 7 pages of 32KB.

Every SM runs the same block:

- **Controller**: Fetches the next instruction, decides the order its shared-memory pages are handled over, sets up semaphores.
- **Loader**: TMA loads into pages.
- **Launcher**: Issues tensor-core MMA instructions.
- **Consumer**: Compute and epilogue.
- **Storer**: TMA stores out, arrives on barrier.

The instruction ring has 2 slots, so the controller decodes instruction `i+1` while instruction `i` runs.
Each `IType` declares the order in which it releases its pages.
As soon as instruction `i` frees a page, instruction `i+1`'s loader can fill it, so the next instruction's weights stream in while the current one is still computing and storing.

![Loader](MegaKittensLoader.png)

The loader for instruction `i+1` starts as soon as instruction `i` releases pages, so the memory pipe stays busy across instruction boundaries.

This overlap is the heart of the design.
It comes from the runtime contract, so it applies to every `IType`, generic or fused, without any compiler planning.

In `MegaKittens`, each `IType` is an opaque `C++` (`ThunderKittens`) struct.
The compiler only sees a coarse `Python` wrapper (tile shape + HBM footprint); it never sees the inner loop, tile liveness, or when a tile is last read.
Because the compiler is blind to what happens inside an `IType`, the human author has to hand-write the per-role hooks and manually declare the page-release order.

## Details

In `MegaKittens`, an operator's split is fixed by the instruction type `IType` that implements it.
An `IType` declares a tile shape, a function that numbers its tiles, and a fixed plan for which shared-memory page holds what.

### Every tensor is a 4D box

`ThunderKittens` addresses global memory as a 4D tensor: (batch, depth, rows, cols).
`MegaKittens` adopts the same convention.
A 2D weight of shape `[4096, 12288]` is treated as `[1, 1, 4096, 12288]`: missing leading dimensions are padded with size 1.

What a `Node` reads or writes is a `TensorRange`: one half-open interval `[start, stop)` per dimension,
in absolute coordinates of the backing tensor.
Slices and selects folded away by the graph cleanup end up here.
A node reading `x[:, 1024:2048]` simply carries the range `[1024, 2048)` on the columns of `x`; no copy exists.

#### Granularity: the shapes an `IType` accepts

Each `IType` lists a `TensorSpec` for every input and output.
A spec has a `dtype`, a granularity, and the shared-memory tile shapes the TMA will move.
The granularity says which multiples each trailing dimension must be.
`validate` rejects the node if any shape, range start or range length isn't a multiple;
it does not fall back to anything else.

`MegaKittens` hardcodes the granularities in the `IType`, but they do not provide the reasoning behind these choices.
However, almost all of them match a limit of Blackwell's tensor cores, TMA or tensor memory, or of the interpreter's fixed layout:
a 2-SM pair, two 128-thread consumer warpgroups and 32KB pages.

| `IType`             | Granularity                | Work per instruction                                                                   |
| ------------------- | -------------------------- | -------------------------------------------------------------------------------------- |
| GEMM (`A x B = C`)  |                            | One `512x256` output tile of `D`, done by a pair of SMs (2 instructions) on Blackwell. |
| RMSNorm             | `x` and `y`: `1x64`        | As many whole rows as fit in one `32KB` page (rows padded to 128 bytes)                |
| Element-wise binary | 128-row tiles `x` a column |
