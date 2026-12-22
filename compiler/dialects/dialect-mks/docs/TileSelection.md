# Tile Selection & Scheduling Policy (`mks`)

This document explains **how schedule parameters (tile sizes and wait granularity) are chosen**
for `mks.schedule`, why both hardware specs and runtime architecture constrain those numbers, and
how that policy stays cleanly separated from `dialect-mks`'s target-neutral IR and verifiers.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). The `mks` IR specification,
phase derivation, box-footprint / event math, and verifier rules live in [`Design.md`](Design.md).

Status: design note. For Hero 1 (`MatMul → ReLU → MatMul`), `dialect-mks` exposes a tunable
`ScheduleConfig` (Criterion 8); the `TargetSpec`-driven analytical filter and autotuner plug into
the same config once `mkt` and `mkgen` execute on hardware.

---

## 1. Policy vs. Mechanism: Target-Informed Numbers in Target-Neutral IR

Obelisk separates **who chooses the numbers** from **who verifies and analyzes them** (following
IREE's `#iree_codegen.lowering_config` and Halide/TVM schedules):

- **Mechanism (`dialect-mks`, target-neutral):** defines `mks.schedule` (`grid`, `stream`, `wait`,
  `reuse`), checks rules S1–S5, derives Task phases, extracts axis-aligned box footprints, and
  proves compile-time constant Event trigger counts for every symbolic size. It knows nothing about
  SMEM bytes, page sizes, MMA instructions, warp counts, or SM counts.
- **Policy (`TargetSpec` heuristic / autotuner, target-informed):** chooses concrete numeric tile
  sizes `(BM, BN, BK)` and wait/reuse policies using **both hardware limits and runtime design**
  (warp specialization, register budgets, SMEM page size, pipeline depth).

### Two levels of tiling (top-down IR, bottom-up constraints)

```text
  IR lowers top-down:               Constraints flow bottom-up:
  mks.schedule (Task tile)          ▲  SMEM pages, pipeline depth, cross-SM alignment
        │                           │
        ▼                           │
  mkt.role / mkt.page               ▲  Warp-specialized role counts, register budgets
        │                           │
        ▼                           │
  mkgen (GPU instructions)          ▲  MMA atoms (WGMMA / tcgen05), TMA swizzle width
```

1. **Task tile (owned by `mks.schedule`):** `[BM, BN]` in `grid` and `BK` in `stream` — the tile
   one SM computes per Task and the stream step it loads per stage. This level governs HBM traffic,
   L2 reuse, cross-SM Event trigger counts, and SMEM page sizing.
2. **Intra-SM / warp tile (owned by `mkt` and `mkgen`):** how consumer warps/warpgroups inside one
   SM subdivide `[BM, BN]` in registers (or TMEM) using hardware MMA atoms and thread coarsening.

Because the hard compiler machinery (phase derivation, footprint overlap, static trigger-count
proofs, and downstream WAR reuse / deadlock verification in `mkt`) depends **only** on the Task
tile numbers, keeping `mks` and `mkt` target-neutral lets us write and prove that machinery once
across every GPU architecture.

---

## 2. Structural Prerequisites: Why Rules S2 and S3 Constrain `grid` vs. `stream`

Before picking numeric tile sizes, `mks` requires every kernel axis to be classified into `grid`
(parallel across Tasks) or `stream` (sequential inside one Task) under two disjoint-write
invariants:

- **S2 — Every reduction axis must be in `stream`:**
  Placing a reduction axis (e.g. `d2` of MatMul) in `grid` would make multiple SMs write partial
  sums into the same output tile—requiring cross-SM atomics (nondeterministic FP rounding,
  violating Criterion 2) and breaking fused epilogues (since $\text{relu}(s_0 + s_1) \neq
  \text{relu}(s_0) + \text{relu}(s_1)$). Keeping reduction axes in `stream` gives one SM full
  ownership of each accumulator. When small-`B` decode needs parallelism along a reduction axis, an
  explicit **Split-Reduction pass** (see [`Design.md` §2](Design.md#2-declarative-schedule--split-k))
  materializes a 3D partial tensor whose split axis is a **free axis** (legally in `grid`),
  followed by a separate merge kernel.
- **S3 — Every `grid` axis must appear in _every_ yielded output:**
  In a multi-output kernel (e.g. yielding both `y: {d0, d1}` and `row_sum: {d0}`), `d1` is a free
  axis (passes S2), yet tiling `d1` across `grid` would make every `(ti, tj)` Task write to the
  exact same slice of `row_sum[ti]`. S3 prevents that write-write race and guarantees every Task
  owns a unique, disjoint slice of every output buffer.

---

## 3. Computing MatMul Tiles `(BM, BN, BK)`

For a MatMul $C[M, N] = A[M, K] \cdot B[K, N]$ (e.g. Hero 1 with `f16` inputs, `f32` accumulators,
`N = K = 4096`), valid Task tiles `(BM, BN, BK)` are governed by five constraints. Numeric
examples below assume a Hopper H100-class warp-specialized runtime (`2` consumer warpgroups + `1`
loader/storer warpgroup, `228 KB` SMEM carved into uniform `16 KB` pages).

### 3.1 Arithmetic intensity (drives `BM` and `BN` up)

Each stream step performs $2 \cdot BM \cdot BN \cdot BK$ FLOPs while loading $(BM + BN) \cdot BK
\cdot \text{sizeof}$ bytes of inputs. For `f16` (`sizeof = 2` bytes):

$$\text{Arithmetic Intensity} = \frac{2 \cdot BM \cdot BN \cdot BK}{(BM + BN) \cdot BK \cdot 2} = \frac{BM \cdot BN}{BM + BN}\;\text{FLOPs/byte}$$

- Larger `BM` and `BN` directly reduce HBM traffic (`64×64` → `32`, `128×128` → `64`, `128×256` →
  `85.3` FLOPs/byte, further multiplied by L2 reuse across SMs).
- **`BK` cancels out of HBM arithmetic intensity.** `BK` is chosen instead for TMA/SMEM transfer
  efficiency, bank-conflict-free swizzling, SMEM pipeline depth, and cross-kernel alignment.

### 3.2 MMA atom & consumer warpgroup divisibility (lower bound / step size)

Each tile dimension must be a clean multiple of the hardware MMA shape times the number of
consumer warps/warpgroups $W_c$:

- On Hopper WGMMA (`f16 → f32`), one warpgroup (128 threads) executes `64 × mma_N × 16`.
  - With $W_c = 2$ consumer warpgroups splitting `M`: `BM` is a multiple of $2 \times 64 = 128$.
  - `BN` is a multiple of `mma_N` (typically `64`, `128`, or `256`).
  - `BK` is a multiple of `16`, and ideally **`64`** for `f16` (`64 × 2B = 128 bytes`), matching
    Hopper's 128B TMA swizzle atom with zero SMEM bank conflicts.
- On Ampere (`mma.sync`), individual warps (32 threads) own sub-tiles coarsened over `16×8×16`
  atoms; on other GPUs, substitute that target's MMA atom and subgroup count.

### 3.3 Register file budget (upper bound on `BM × BN`)

When accumulators live in `f32` registers across $W_c$ consumer warpgroups (128 threads each):

$$\text{accum regs / thread} = \frac{(BM / W_c) \times BN}{128}$$

Under warp specialization, the loader/storer warpgroup sheds registers (e.g. ~40 regs/thread) so
each consumer warpgroup can use up to ~232 regs/thread (hardware hard cap: 255 regs/thread):

| `(BM, BN)` ($W_c = 2$) | `f32` accum regs / thread | Feasibility                                            |
| ---------------------- | ------------------------- | ------------------------------------------------------ |
| `(128, 128)`           | `64`                      | Fits with ample headroom for epilogue (`cast`, `relu`) |
| `(128, 256)`           | `128`                     | Fits cleanly                                           |
| `(256, 256)`           | `256`                     | **Exceeds 255 — register spills (rejected)**           |

_(On Blackwell `tcgen05`, accumulators move into dedicated TMEM, lifting this register ceiling and
making `256×256` feasible.)_

### 3.4 SMEM capacity, uniform page size, & pipeline depth `D` (upper bound on `(BM + BN) × BK`)

To hide HBM latency (~400–600 cycles) behind Tensor Core compute, the loader → consumer ring
buffer needs $D \ge 3$ (ideally `4`) pipeline stages:

$$D \cdot (BM \cdot BK + BN \cdot BK) \cdot \text{sizeof}(f16) + \text{epilogue\_smem} \le \text{SMEM}_{\max}$$

In a paged-SMEM megakernel (such as HazyResearch `mk-v2` / Obelisk's `!mkt.page`), SMEM is divided
into uniform fixed-size pages (e.g. `16 KB`, giving ~13 usable pages on H100's `228 KB` SMEM) so
different kernels share one page pool without fragmentation. Each tile's byte size should match a
small integer number of pages:

| `(BM, BN, BK)` (`f16`) | `A` tile          | `B` tile          | Stage size        | Pipeline fit (`228 KB` / `16 KB` pages)            |
| ---------------------- | ----------------- | ----------------- | ----------------- | -------------------------------------------------- |
| `(128, 128, 64)`       | `16 KB` (1 page)  | `16 KB` (1 page)  | `32 KB` (2 pages) | **`D = 4` stages = 8 pages (`128 KB`)** + epilogue |
| `(128, 256, 64)`       | `16 KB` (1 page)  | `32 KB` (2 pages) | `48 KB` (3 pages) | **`D = 3` stages = 9 pages (`144 KB`)** + epilogue |
| `(128, 128, 128)`      | `32 KB` (2 pages) | `32 KB` (2 pages) | `64 KB` (4 pages) | Only `D = 2–3` stages (less latency hiding)        |

### 3.5 SM utilization (wave quantization) & megakernel cross-kernel alignment

- **SM utilization:** Total Tasks = $\lceil M / BM \rceil \cdot \lceil N / BN \rceil$. Tiles that
  are too large leave SMs idle or create costly tail waves (e.g. for small `B` decode, smaller
  `BM` and/or Split-K is needed). When `B` is symbolic at compile time, the host can optionally
  dispatch between a small-`B` and large-`B` schedule outside the megakernel (keeping dynamic
  branches off the static GPU fast path, Criterion 6).
- **Megakernel cross-kernel coupling (`Design.md` §5):** Unlike standalone GEMM libraries that
  tile every MatMul independently, in a megakernel a producer's output tile feeds the consumer's
  input tile. For `MatMul1 → MatMul2` to achieve `trigger_count = 1` over symbolic `B` and L2-hot
  `wait = { in 0: stream_step }`:
  - Along symbolic `d0` (`B`): `MatMul1.BM` must be an integer multiple of `MatMul2.BM` (typically
    `128 == 128`).
  - Along the connecting `4096` dimension (`MatMul1.d1 → MatMul2.d2`): `MatMul1.BN` must be an
    integer multiple of `MatMul2.BK` ($T_p = m \cdot T_c$, $m \ge 1$).
  - **Key Hero 1 optimization:** setting `MatMul1` to `grid = [d0: 128, d1: 128], stream = [d2: 64]`
    and `MatMul2` to `grid = [d0: 128, d1: 128], stream = [d2: 64], wait = { in 0: stream_step }`
    gives $T_p = 128 = 2 \cdot 64 = 2 \cdot T_c$:
    - Still **`trigger_count = 1`** (each pair of `MatMul2` stream steps `2*tj`, `2*tj + 1` maps
      to `MatMul1` Event `E_r(ti, tj)`).
    - Keeps **both** `MatMul1` and `MatMul2` on uniform **`16 KB` (`128×64`) single-page SMEM
      tiles**, allowing deeper pipelining (`D = 4`) than `MatMul2` with `d2: 128`.

---

## 4. Choosing Wait Granularity (`task` vs. `stream_step`)

Only **gated operands** (kernel inputs written by an earlier kernel in the graph) require an Event
wait. **Ungated operands** (graph inputs already resident in HBM, such as `C` in `Z = Y @ C`) are
never awaited.

For a gated operand `Y` produced by `MatMul1` (`Y = relu(A @ B)`) and read by `MatMul2`
(`Z = Y @ C`), synchronization can happen at three levels:

1. **Whole-kernel launch boundary (baseline, outside Obelisk):** every Task of `MatMul1` finishes
   and writes the entire `Y` tensor before any Task of `MatMul2` starts.
2. **`wait = task` (default in `mks.schedule`):** Task `(m, n)` of `MatMul2` waits **once** before
   its stream begins for its entire Task footprint on `Y` — i.e., all tiles in tile-row
   `Y[m, 0..K_tiles]`, without waiting for other rows `m' != m`.
3. **`wait = stream_step`:** inside its stream, Task `(m, n)` waits **per stream step `k`** (or
   once per `m` steps when producer tile size $T_p = m \cdot T_c$) only for the Event covering that
   step's footprint `Y[m, k]`, starting compute as soon as `Y[m, 0]` lands while other SMs are
   still producing `Y[m, 1..]`.

### Hardware tradeoffs (`4096 × 4096` `f16` `Y` = `32 MB`, tiled `128 × 128` → `32 × 32` tiles)

| Aspect                           | `wait = task`                                                                                   | `wait = stream_step`                                                                                            |
| -------------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Event counter count              | `32` (1 per tile-row `m`)                                                                       | `1,024` (1 per tile `(m, k)`)                                                                                   |
| Event array size (4 B / counter) | `128 B` (`4 KB` cache-line padded)                                                              | `4 KB` (`128 KB` cache-line padded; ~0.01% of `Y`, fits in L2)                                                  |
| Producer signaling               | `32` SMs issue `atomicAdd` to the **same** Event (`trigger_count = 32`) → cache-line contention | Each producer writes its **own** slot (`trigger_count = 1`) → plain release store, **zero producer contention** |
| Consumer waiting                 | **1** wait before the stream starts                                                             | **1 wait per Event span** along the stream, polled by every consumer Task `(m, n)` sharing row `m`             |

- **When `stream_step` wins:**
  - **Wavefront overlap:** `MatMul2` starts retiring work as soon as `Y[m, 0]` finishes instead of
    idling until the whole row `Y[m, :]` completes.
  - **L2-hot consumption:** `MatMul2` reads `Y[m, k]` shortly after `MatMul1` writes it, keeping
    the intermediate hot in L2 instead of spilling `32 MB` to HBM and reading it back.
  - **Zero producer atomic contention:** when $T_p = m \cdot T_c$ gives `trigger_count = 1`, each
    Event slot has a single writer.
- **Costs of `stream_step` (and when `task` wins):**
  - **Per-step consumer polling:** the loader warp checks an Event every step (or every `m` steps),
    and if consumers arrive early, all `N`-Tasks for row `m` spin-poll `event[m, k]` in L2.
  - **Cache-line false sharing:** tightly packed 4-byte counters share 128-byte L2 cache lines
    between neighboring `(m, k)` tiles; padding eliminates false sharing at modest L2 cost.
  - **Counter reset / epoch tracking:** more Event slots must be reset or advanced between launches.
  - **No overlap to exploit:** if `MatMul1` saturates all SMs and finishes before `MatMul2` Tasks
    are dispatched, or if the stream axis has very few steps, `stream_step` pays per-step wait
    overhead with no overlap gain and `task` is preferable.

Because the winner depends on wave occupancy, L2 pressure, and stream length, `wait` stays a
**per-operand tunable parameter** in `mks.schedule` (Criterion 8), while `dialect-mks` enforces
Rule S5 and proves compile-time constant trigger counts for both modes (`Design.md` §5).

---

## 5. Two-Stage Selection Architecture

Rather than baking one magic formula into a compiler pass (violating Criterion 8), tile selection
works in two stages:

1. **Analytical constraint filter (microseconds, CPU-only):**
   Given a `TargetSpec` (SMEM capacity, page size, MMA atom, consumer warpgroups, register budget,
   SM count), enumerate the small discrete grid of legal multiples (`BM, BN ∈ {64, 128, 256}`,
   `BK ∈ {32, 64, 128}`), discard any candidate violating Constraints 3.2–3.4, and filter
   cross-kernel pairs through `dialect-mks`'s `verify_scheduled_graph`. This typically leaves only
   **~4–8 verified candidate schedules**.
2. **Heuristic ranker + autotuner:**
   - **Default heuristic (no GPU required at compile time):** rank verified candidates by
     arithmetic intensity $\frac{BM \cdot BN}{BM + BN}$, preferring $D \ge 3$ pipeline stages,
     uniform page fit, and `trigger_count = 1` `stream_step` alignment.
   - **Autotuner (peak performance, Criterion 8):** benchmark the ~4–8 verified candidates on the
     target GPU and pick the fastest.
