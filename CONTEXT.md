# Obelisk

A compiler that turns tensor programs into one persistent GPU program. This file is the shared
vocabulary for its design; it defines terms and nothing else.

## Language

### Hardware

**SM**:
A streaming multiprocessor: one of the GPU's independent processing units.
_Avoid_: core, block

**HBM**:
The GPU's large main memory, where whole tensors live. Slow to reach from an SM.
_Avoid_: global memory, device memory, VRAM

**SMEM**:
The small, fast memory private to one SM (about 227 KB on current NVIDIA GPUs).
_Avoid_: shared memory, scratch

**Megakernel**:
The single persistent GPU program that runs every Task of a graph, instead of one launch per op.
It is the only thing launched on the GPU.
_Avoid_: persistent kernel, kernel (for the launched program)

### The math

**Dimension**:
One entry of a tensor's shape, either a fixed size or a named symbol.
_Avoid_: axis (when talking about a tensor's shape)

**Axis**:
An index of a kernel's iteration space, written positionally as `d0`, `d1`, `d2`, … (e.g.
`C[d0, d1] = sum over d2 of A[d0, d2] * B[d2, d1]`).
_Avoid_: loop, index, iterator, dim

**Free axis**:
An axis that appears in the result. Each position along it is computed independently.
_Avoid_: parallel loop, output index

**Reduction axis**:
An axis that is summed away and does not appear in the result.
_Avoid_: summed index, contracted index, reduction loop

**Iteration space**:
The set of all axes of a kernel together with their sizes.
_Avoid_: loop nest, domain

**Access map**:
For one tensor, the statement of which axis (or pinned `0` for a size-1 dimension) indexes each of
its dimensions.
_Avoid_: indexing map, subscript

**Projected permutation**:
An access map that drops unused axes (**projection**) and reorders the kept axes (**permutation**),
using each axis at most once (plus optional pinned `0` entries for size-1 dimensions). Allows
identity (`[d0, d2]`), transpose (`[d2, d1]`), and rank-lowering broadcast (`[d2]`); forbids
diagonals (`[d0, d0]`) and affine combinations (`[d0 + d1]`).
_Avoid_: projective permutation

**Pinned zero**:
A constant `0` entry in an access map for a size-1 tensor dimension (e.g. `bias[0, d1]` on
`[1, 4096]` or a `keepdim` output `[d0, 0]` on `[B, 1]`). Always indexes that dimension at `0` and
is dropped when forming the interior `mkf.field`, avoiding dummy size-1 axes in the iteration space.

**Elementwise op**:
An op where each result element depends only on the same position of its inputs (broadcasting
automatically by axis identity when operand axis sets differ).
_Avoid_: pointwise op, map (as a noun for the concept)

**Accumulation dtype**:
The element type in which a reduction's running total is kept, which may be wider than the stored result.

### Kernels and fusion

**Kernel**:
A set of ops that share one iteration space, held by a single op in the graph. It contains only
math; it is the unit that fusion builds and that a schedule is attached to. A kernel is never
launched on the GPU by itself: it runs as Tasks inside the megakernel.
_Avoid_: group, fused op, dispatch region, sub-kernel

**Fusion**:
Putting two ops into one kernel so the value between them is never written to HBM.
_Avoid_: merging, inlining

**Field**:
A value inside a kernel, indexed by an unordered subset of the kernel's axes and carrying one element
dtype (`mkf.field <{d0, d2}, f16>`). Every value inside a kernel—input, intermediate, scalar (`{}`),
or output—is a field; it carries no HBM layout, tile size, or device.

**Virtual tensor**:
A field produced inside a kernel that is never stored in HBM (the outcome of fusion).
_Avoid_: intermediate, temporary

**Accumulator**:
The running total of a reduction, held for one tile of the result.

**Prologue**:
The ops of a kernel that depend on no stream axis and no reduction, running once per Task before
the stream begins.

**Epilogue**:
The ops of a kernel that run once per Task (or once per outer free-stream step), after the
reduction finishes and before the result is stored.

### Schedule

**Schedule**:
The choice of how a kernel's axes are cut and walked, and at what granularity gated operands are
awaited. It never changes what the kernel computes (beyond floating-point reduction reassociation).

**Tile**:
A fixed-size block of a tensor.
_Avoid_: block, chunk, page

**Tile size**:
The number of elements a tile spans along one axis. It is a count of elements, not bytes.
_Avoid_: block size

**Grid axis**:
An axis whose tiles are handed to different Tasks, one Task per tile.
_Avoid_: parallel axis, outer loop

**Stream axis**:
An axis whose tiles one Task walks through in sequence.
_Avoid_: stream loop, for-loop dimension, mainloop, inner loop

**Stream step**:
The work a Task does for one tile along a stream axis.
_Avoid_: iteration

**Padded axis**:
An axis whose size is not a multiple of its tile size, so the last tile is partly empty.

### Execution

**Task**:
The unit of work that runs on one SM: one tile of a kernel's grid.
_Avoid_: instruction, job, block

**Footprint**:
The region of each tensor that one Task reads or writes (before scheduling, an unscheduled kernel
spans the whole tensor). Under projected-permutation access maps, every Task's footprint is an
**exact axis-aligned box**: one independent `[lo, hi)` interval per tensor dimension, with no
diagonals, skews, or over-approximation.
_Avoid_: access region, coordinate relation

**Event**:
A counter that Tasks advance when they finish and that other Tasks wait on. Covers both data
dependencies (RAW: producer → consumer) and buffer-reuse releases (WAR: reader → next writer).
_Avoid_: barrier, readiness counter, semaphore

**Trigger count**:
The number of Task completions an event needs before the Tasks waiting on it may start.

**Wait span**:
The element width along one tensor dimension that a consumer's `event_wait` requires to be ready
(its tile size under `grid` or `wait = stream_step`, or the whole dimension under `wait = task`).
_Avoid_: effective grain

**Event span**:
The element width along one tensor dimension covered by a single Event counter (either a static
span `G` or the whole dimension), chosen so each producer signals one Event and each consumer wait
polls one Event.
_Avoid_: event grain

**Gated operand**:
A kernel input written by another kernel, so reading it must wait for an event.
_Avoid_: activation

**Ungated operand**:
A kernel input that no kernel writes, so it can be read at any time.
_Avoid_: weight

**Role**:
A warp-specialized partition inside a Task (`loader`, `consumer`, or `storer`) with an explicit warp
count and register budget. Roles are isolated: no SSA value defined in one role may be used in
another; roles communicate only through Channels.
_Avoid_: warp group, partition

**Channel**:
A bounded, typed FIFO pipe connecting one producer Role (`tx`) to one consumer Role (`rx`) inside a
Task. Moves SMEM Pages with static push/pop rates; `mkgen` lowers a Channel to a circular SMEM ring
buffer or a shared physical SMEM page pool.
_Avoid_: ring, queue (in IR names)

**Page**:
A linear ownership handle to one fixed-size SMEM slot holding a static tile (`mkt.page <[128, 64], f16>`).
Each Page SSA value is used exactly once, preventing data races between Roles by construction.
_Avoid_: smem buffer, staging slot

**Token**:
A linear receipt (`mkt.token`) returned by an asynchronous operation (`load_async`, `store_async`,
`mma_async`). Must be redeemed exactly once by `mkt.wait` or transferred across a Channel via
`mkt.ch_push_async`.
_Avoid_: future, handle, barrier
