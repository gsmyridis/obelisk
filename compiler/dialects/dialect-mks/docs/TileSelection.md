# Tile Selection & Scheduling Policy (`mks`)

This document explains how to choose the numbers in an `mks.schedule`: tile sizes and wait granularity.
Hardware limits and the design of the runtime both constrain them.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md), and "Criterion N" refers to
[`CLAUDE.md`](../../../../CLAUDE.md). [`Design.md`](Design.md) specifies the schedule attribute and its rules.

**What exists today:** `schedule_graph` takes the tile sizes in a `ScheduleConfig` and uses them for every
kernel. Each target (`choose_configs` in `compiler/mkgen/src/target/*/policy.rs`) picks one of two fixed
configurations: `64 × 64 × 128` with `wait = task` for a small static batch, and `128 × 128 × 64` with
`wait = stream_step` otherwise. With `ScheduleConfig::few_rows`, a product with few rows gets tiles of its own,
as narrow as it takes for each SM to have one Task, unless they would be very long for their width.
If each row picks a 4-bit matrix of its own and there are too many rows for that, a target can ask for a fixed
width (`FewRowTiles::shared_tile_n`), because it computes rows with the same matrix together.
With `ScheduleConfig::many_cols`, a kernel with many columns gets wider tiles instead. The analytical filter and the autotuner of §5 are not written yet.

---

## 1. Policy and Mechanism

- **Mechanism** (`dialect-mks`): represents a schedule, checks the rules S1 to S6, derives phases, and
  computes constant trigger counts. It knows nothing about SMEM, instructions, warps or SM counts.
- **Policy** (a heuristic or an autotuner): picks the numbers `(BM, BN, BK)` and the wait granularity. It
  needs both the limits of the hardware and those of the runtime, such as register budgets and page size.

There are two levels of tiling. This document is about the first:

1. **The tile of a Task**, in `mks.schedule`: `[BM, BN]` in `grid` and `BK` in `stream`. It determines HBM
   traffic, reuse in L2, trigger counts and the size of SMEM pages.
2. **The tile of a warp**, in `mkgen`: how the consumer warps split `[BM, BN]` between them, in multiples of
   the MMA instruction's shape.

The IR is lowered from the first to the second, but limits flow the other way: MMA shapes, registers and
SMEM bound the tile of a Task.

---

## 2. What the Rules Already Fix

Two rules decide where an axis may go before any size is picked:

- **S2: every reduction axis is in `stream`.** With `d2` of a matrix product in `grid`, several SMs would add
  partial sums to one output tile. That needs atomics between SMs, whose order is not deterministic, and it
  breaks a fused epilogue, because $\text{relu}(s_0 + s_1) \neq \text{relu}(s_0) + \text{relu}(s_1)$. For more
  parallelism than the free axes give, a later pass on `mkt` shares a Task among several SMs and merges the
  parts in a fixed order ([`Design.md` §2](Design.md#2-declarative-schedule--axis-partition)).
- **S3: every grid axis is in every output.** If a kernel yields `y {d0, d1}` and `row_sum {d0}`, then `d1` in
  `grid` would let all Tasks `(ti, *)` write the same `row_sum[ti]`.

---

## 3. Computing MatMul Tiles `(BM, BN, BK)`

For a matrix product $C[M, N] = A[M, K] \cdot B[K, N]$ (e.g. `f16` inputs, `f32` accumulators,
`N = K = 4096`), five constraints bound the tile `(BM, BN, BK)`. The numbers below assume a Hopper GPU
such as the H100 with 2 consumer warpgroups, one warpgroup for loader and storer, and `228 KB` of SMEM in
pages of `16 KB`.

### 3.1 Arithmetic intensity: a reason for large `BM` and `BN`

Each stream step does $2 \cdot BM \cdot BN \cdot BK$ floating-point operations and loads
$(BM + BN) \cdot BK$ elements. For `f16`, with 2 bytes per element:

$$\text{Arithmetic intensity} = \frac{2 \cdot BM \cdot BN \cdot BK}{(BM + BN) \cdot BK \cdot 2} = \frac{BM \cdot BN}{BM + BN}\;\text{FLOPs/byte}$$

- Larger `BM` and `BN` mean less HBM traffic: `64×64` gives 32 FLOPs/byte, `128×128` gives 64 and `128×256`
  gives 85.3. Reuse in L2 between SMs comes on top.
- `BK` cancels out. It is chosen for efficient transfers, SMEM layout, pipeline depth and alignment with
  other kernels.

### 3.2 MMA shape and warpgroups: the step size

Each tile dimension must be a multiple of the MMA shape times the number of consumer warpgroups $W_c$ that
split it. On Hopper, one warpgroup of 128 threads runs WGMMA on `64 × mma_N × 16` elements for `f16 → f32`:

- `BM` is a multiple of $W_c \cdot 64$, so of 128 with two warpgroups that split `M`.
- `BN` is a multiple of `mma_N`, typically 64, 128 or 256.
- `BK` is a multiple of 16, and ideally of 64 for `f16`: 64 elements are 128 bytes, the width of Hopper's TMA
  swizzle, which avoids SMEM bank conflicts.

Other GPUs have other shapes. On Ampere, for example, single warps run `mma.sync` on `16 × 8 × 16`.

### 3.3 Registers: an upper bound on `BM × BN`

On Hopper the `f32` accumulators live in registers, spread over the 128 threads of each consumer warpgroup:

$$\text{accumulator registers per thread} = \frac{(BM / W_c) \times BN}{128}$$

A thread can have at most 255 registers. With warp specialization the loader and storer need only about 40,
which leaves about 232 for each consumer thread:

| `(BM, BN)`, $W_c = 2$ | Accumulator registers per thread | |
| --- | --- | --- |
| `(128, 128)` | 64 | Fits, with room for the epilogue |
| `(128, 256)` | 128 | Fits |
| `(256, 256)` | 256 | Exceeds 255 |

On Blackwell, accumulators live in TMEM instead, which has 128 rows by 512 columns per SM. With $P$ products in
one kernel the bounds are `BM ≤ 128` and `P × BN ≤ 512`, whatever the register budget. `BM` is 64 or 128, the
rows of one `tcgen05.mma`, and one consumer warpgroup reads them all.

### 3.4 SMEM and pipeline depth: an upper bound on `(BM + BN) × BK`

To hide the latency of HBM, roughly 400 to 600 cycles, the loader works several steps ahead of the consumer.
A pipeline depth `D` of at least 3, better 4, needs

$$D \cdot (BM \cdot BK + BN \cdot BK) \cdot \text{sizeof}(f16) + \text{epilogue SMEM} \le \text{SMEM}_{\max}$$

SMEM is divided into pages of one size, so that different kernels can share them. A tile should fill a small
whole number of pages. With pages of `16 KB`:

| `(BM, BN, BK)` in `f16` | Left tile | Right tile | One step | Depth that fits |
| --- | --- | --- | --- | --- |
| `(128, 128, 64)` | 1 page | 1 page | 2 pages | `D = 4` takes 8 pages |
| `(128, 256, 64)` | 1 page | 2 pages | 3 pages | `D = 3` takes 9 pages |
| `(128, 128, 128)` | 2 pages | 2 pages | 4 pages | `D = 2` or `3` |

### 3.5 SM utilization and alignment between kernels

- **Enough Tasks to keep HBM or the MMA units busy.** A kernel has
  $\lceil M / BM \rceil \cdot \lceil N / BN \rceil$ Tasks. If the tiles are too large, SMs stay idle. A small batch needs a smaller `BM`. If the batch size is symbolic, the host could
  choose between two compiled schedules, which keeps the branch off the GPU (Criterion 6).
- **Not necessarily a Task for every SM.** With few rows, reading the weights takes longer than multiplying
  them, so the time is set by HBM. HBM is busy as long as enough bytes are on their way:

  $$\text{SMs} \cdot D \cdot \text{weight bytes per step} \ge \text{bandwidth} \cdot \text{latency}$$

  On an H100 the right side is `3.35 TB/s · 2 us`, about 7 MB, where 2 us is how long the first page of a
  Task takes when all SMs start to load at once. The gate and up projections of Qwen3-1.7B have 96 Tasks,
  each with two weight tiles of 16 KB per step and `D = 4`. That is 12.6 MB, although 36 SMs are idle. In
  recorded runs these 96 SMs read about 3.1 TB/s, so narrower tiles could gain little there.
- **Alignment.** The output tile of one kernel feeds the input tile of the next, so their sizes cannot be
  chosen separately. To get a trigger count of 1 on `MatMul1 → MatMul2` ([`Design.md`](Design.md) §5):
  - along `B`, `BM` of `MatMul1` must be a multiple of `BM` of `MatMul2`,
  - along the shared dimension, `BN` of `MatMul1` must be a multiple of `BK` of `MatMul2`.

  `128 × 128 × 64` for both kernels satisfies this: two stream steps of `MatMul2` read one tile of `MatMul1`. All
  input tiles are `128 × 64` elements, which is one page.

---

## 4. Choosing Wait Granularity (`task` vs. `stream_step`)

Only a **gated operand** needs a wait. Say `MatMul1` computes `Y = relu(A @ B)` and `MatMul2` computes
`Z = Y @ C`. With one kernel launch per op, `MatMul2` would start after all of `Y` is done. In a megakernel
there are two finer choices:

- **`wait = task`**, the default of the attribute: Task `(m, n)` of `MatMul2` waits once, before its stream, for
  row `m` of tiles of `Y`.
- **`wait = stream_step`**: it waits before each step `k` for the tile `Y[m, k]`, and starts computing while other
  SMs still produce `Y[m, 1..]`.

For `Y` with `4096 × 4096` elements in `f16` and tiles of `128 × 128`:

| | `wait = task` | `wait = stream_step` |
| --- | --- | --- |
| Number of Events | 32, one per row of tiles | 1,024, one per tile |
| Signals | 32 Tasks add to the same counter | Each Task has a counter of its own |
| Waits | One per Task | One per stream step |

**For `stream_step`:** `MatMul2` starts earlier, reads `Y` while it is likely still in L2, and producers do not
contend for a counter.

**For `task`:** the loader polls once and not in every step. There are fewer counters to store and to reset
between launches, and tightly packed counters can share a cache line. If all of `MatMul1` finishes before any
Task of `MatMul2` runs, or the stream has few steps, waiting per step gains nothing.

Which one wins depends on the workload, so `wait` is a parameter per operand (Criterion 8). `dialect-mks`
checks it with rule S5 and computes constant trigger counts for both.

---

## 5. Planned: Selecting Tiles Automatically

1. **Filter on the CPU.** Given a `TargetSpec` with SMEM capacity, page size, MMA shape, consumer
   warpgroups, register budget and SM count, list the few candidates `BM, BN ∈ {64, 128, 256}` and
   `BK ∈ {32, 64, 128}`. Drop those that violate §3.2 to §3.4, and check the rest with
   `verify_scheduled_graph`.
2. **Rank or measure.** By default, rank by arithmetic intensity, and prefer a pipeline depth of at least 3,
   tiles that fill whole pages, and `stream_step` waits with trigger count 1. With a GPU at hand, an autotuner
   can measure the remaining candidates instead (Criterion 8).
