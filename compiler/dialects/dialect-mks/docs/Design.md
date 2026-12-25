# `mks` Dialect Design

`mks` (`mksched`) is Obelisk's **separate, target-neutral scheduling dialect** (following MLIR/IREE's
`#iree_codegen.lowering_config` pattern). It attaches declarative `mks.schedule` attributes onto
[`mkf.kernel`](../../dialect-mkf/docs/Design.md) operations without duplicating `mkf` ops or types,
and owns schedule verification, demand-driven task phase derivation, split-reduction transforms, and
statically decidable cross-SM footprints and event trigger counts.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). The schedule-free math and
fusion IR lives in [`dialect-mkf/docs/Design.md`](../../dialect-mkf/docs/Design.md). Tile selection
policy and hardware/runtime constraints live in [`TileSelection.md`](TileSelection.md).

Status: V1 implemented.

---

## 1. Pipeline Position & Crate Boundary

`mks` sits at the boundary where a `TargetSpec` or autotuner supplies numeric tile sizes, while the
IR and all analyses remain **target-neutral** (shared across every GPU architecture):

1. **`mkg` & `mkf` (target-independent, schedule-free):** whole-tensor math, lowering to
   `mkf.kernel`, and structural fusion. `dialect-mkf` knows nothing about schedules or GPUs.
2. **`mks` (target-informed parameters, target-neutral IR & verifier):**
   - Attach `schedule: mks.schedule <...>` onto each `mkf.kernel`'s `attr_dict` (grid/stream tile
     sizes, wait granularity, multi-pass reuse policy).
   - Run target-neutral schedule verification, demand-driven phase derivation, box-footprint
     extraction, and static trigger-count verification.
3. **`mkt` (target-neutral execution IR):** lower scheduled `mkf.kernel`s to parametric Task
   families, Event families, logical HBM buffers (and later WAR buffer reuse), and isolated
   `mkt.role` blocks.
4. **`mkgen → Mojo` (target-locked codegen):** emit TMA, `mbarrier`, WGMMA/`tcgen05`, TMEM, SMEM
   swizzles, and SM placement.

**Why attach `mks.schedule` onto `mkf.kernel` instead of duplicating `mkf` ops?**

- Separating `dialect-mkf` and `dialect-mks` enforces **Criterion 2** (semantics separate from
  schedule) at the Cargo crate level: fusion passes in `dialect-mkf` can never depend on target
  info or tile sizes.
- Attaching `schedule: mks.schedule <...>` inside `mkf.kernel`'s `attr_dict` avoids duplicating
  `KernelOp`, `FieldType`, `ContractOp`, `ReluOp`, etc., while keeping scheduled programs printable,
  parsable, and verifiable as standalone textual IR.

**Why schedule in `mks` before `mkt` instead of deferring tile sizes to `mkgen`?**
`mkt` cannot be built without tile sizes: Task footprints determine which cross-SM Events exist and
their trigger counts, and every SMEM page (`!mkt.page`) in `mkt` must have a static shape. Keeping
`mks` and `mkt` **target-neutral IR** means we write the hardest compiler components—footprint
analysis, static trigger counts, bufferization/WAR reuse, and deadlock-freedom proofs—**once**, and
share them across every GPU target.

---

## 2. Declarative Schedule, Axis Partition, & Split-K

```text
mks.schedule <
  grid    = [d0: 128, d1: 128],
  cluster = [d0: 2, d1: 1],          // optional; default = 1 per grid axis (single SM)
  stream  = [d2: 64],
  wait    = { in 0: stream_step },   // optional; default = task
  reuse   = { in 0: reload }         // optional for multi-pass: reload | retain
>
```

- **Attribute safety in Pliron:** `mks.schedule` references kernel inputs by **operand index**
  (`in 0`), never by SSA value names (attributes are context-interned and cannot hold `Value`s).
- **Optional `cluster` (multi-SM cooperation):** every `cluster` axis must be a `grid` axis with a
  strictly positive CTA count dividing that axis's `grid` tile size (`grid_tile % cluster_size ==
  0`). Any omitted `grid` axis defaults to `1` (single SM). One `grid` tile remains one logical
  cooperative Task for Event footprints and symbolic trigger counts, while `mkt` / `mkgen` lower
  each cluster Task across `cluster_size` cooperating CTAs (e.g. Blackwell `tcgen05` `cta_group::2`
  or Hopper TMA multicast), each owning a static `grid_tile / cluster_size` sub-tile.
- **Strictly iteration-space only:** warp counts, register budgets, SMEM pipeline depth, SM count,
  and SM assignment live in `mkt` / `mkgen`, never in `mks`.
- **Padded axes allowed:** both static and symbolic axes may be non-divisible by their tile size.
  Out-of-bounds reads along a reduction axis are masked to the reduction's identity element (`0.0`
  for `add`/`contract`, `-inf` for `max`); out-of-bounds stores are clipped.
- **Axis partition freedom (`reduced ⊆ stream`, _not_ `reduced == stream`):**
  The legal space/time partition of a kernel's axes is bounded by two subset invariants:
  ```text
  reduced ⊆ stream           (every reduction axis runs sequentially inside one Task)
  grid    ⊆ common_outputs   (every grid axis appears in every yielded output for disjoint writes)
  grid ⊔ stream = all_axes
  ```
  Notice `stream` is **not** restricted to reduction axes — free axes legitimately belong in
  `stream` in two situations:
  1. **Multi-output kernels with differing output ranks (mandatory for correctness):** if a kernel
     yields both `out0: [B, 4096]` (`{d0, d1}`) and `out1: [B]` (`{d0}`)—even with zero reductions
     (`reduced = ∅`)—`d1` cannot go in `grid` because distinct `(ti, tj)` Tasks would race writing
     the same `out1[ti]` slice. `d1` **must** be placed in `stream` (`grid = [d0: 128], stream = [d1: 64]`).
  2. **Streaming a free axis inside one Task (space-vs-time scheduling choice):** any free axis in
     `common_outputs \ reduced` may legally sit in either `grid` (parallel across SMs) or `stream`
     (sequential inside one SM). For example:
     - Elementwise row-streaming (`grid = [d0: 128], stream = [d1: 64]` on `[B, 4096]`,
       `reduced = ∅`) walks a whole row per Task instead of spawning `32×` more tiny Tasks.
     - Nested MatMul streaming (`grid = [d0: 128], stream = [d1: 128, d2: 64]`, `reduced = {d2}`)
       sweeps output columns `d1` sequentially on one SM while keeping the `A` row hot in L1/SMEM.
- **Split-K (when small-`B` decode needs it):** reduction axes never appear in `grid`. Instead, a
  deterministic **Split-Reduction pass** in `dialect-mks` (like Halide/TVM `rfactor` and MLIR
  `PartialReductionOpInterface`) splits a single-pass reduction into `@k_partial` (adds grid axis
  `s: S`, strips epilogue, writes `[S, ...]` in `accum_dtype`) followed by `@k_merge` (reduces `s`
  in `stream`, hosts the original epilogue, waits on `trigger_count = S`). Deterministic FP order,
  zero atomic adds, zero special cases in `mkt`.

### Structured ops

A lookup by a runtime index, decode attention with its KV-cache update, and argmax have no
projected-permutation access maps, so no `mkf.kernel` can express them. They pass through `mkf` as
they are and become one Task family each. `StructuredOpInterface` (in `mkg`) tells `mks` what it needs:

| Method             | Says                                                                                          |
| ------------------ | --------------------------------------------------------------------------------------------- |
| `grid_axes`        | For each result dimension: independent `Rows`, a `Fixed` number of elements per Task, or `Whole` |
| `operand_reads`    | For each operand dimension: the Task's own tile along a grid axis, or `Whole`                 |
| `updated_operands` | Operands whose buffer the op also writes                                                      |

- **Schedule:** the grid follows from `grid_axes`; `stream` is empty and `wait` is always `task`.
  `ScheduleConfig::tile_row` sets the rows per Task, 1 by default, so that a batch spreads over as many
  SMs as it can. A symbolic batch uses `tile_m`, because the next kernel waits for `tile_m` rows at
  once, and with smaller Tasks the trigger count would depend on the symbol (§5).
- **Events:** the accesses go through the same alignment table as those of kernels.
- **In-place updates:** attention appends to its KV caches. Values stay immutable for everyone else,
  because an updated operand must be a graph input with exactly one use. `mkg` checks this, and `mkt`
  checks the buffers again (T4).

---

## 3. Concrete Scheduled IR Examples

### 3.1 Two-Layer MLP: `MatMul → ReLU → MatMul` (scheduled via `mks.schedule` in `attr_dict`)

```text
mkg.graph @mlp : builtin.function <(
    mkg.tensor <[B, 4096], f16, gpu:0>,
    mkg.tensor <[4096, 4096], f16, gpu:0>,
    mkg.tensor <[4096, 4096], f16, gpu:0>
) -> (mkg.tensor <[B, 4096], f16, gpu:0>)> {
  ^entry(x: mkg.tensor <[B, 4096], f16, gpu:0>,
         w1: mkg.tensor <[4096, 4096], f16, gpu:0>,
         w2: mkg.tensor <[4096, 4096], f16, gpu:0>):

    r = mkf.kernel (x, w1) [
      in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
      out_accesses: mkf.accesses [[d0, d1]],
      schedule: mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
    ] : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
        -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
      ^body(a: mkf.field <{d0, d2}, f16>,
            b: mkf.field <{d1, d2}, f16>):
        acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>
        f16 = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
        rel = mkf.relu (f16) : mkf.field <{d0, d1}, f16>
        mkf.yield (rel)
    }

    y = mkf.kernel (r, w2) [
      in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
      out_accesses: mkf.accesses [[d0, d1]],
      schedule: mks.schedule <
        grid   = [d0: 128, d1: 128],
        stream = [d2: 64],
        wait   = { in 0: stream_step }
      >
    ] : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
        -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
      ^body(a: mkf.field <{d0, d2}, f16>,
            b: mkf.field <{d1, d2}, f16>):
        acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>
        f16 = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
        mkf.yield (f16)
    }

    mkg.output (y)
}
```

### 3.2 `RMSNorm → MatMul` (1-pass single-stream schedule)

```text
y = mkf.kernel (x, g, w) [
  in_accesses: mkf.accesses [[d0, d2], [d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule: mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
] : (mkg.tensor <[B, 4096], bf16, gpu:0>,
     mkg.tensor <[4096], bf16, gpu:0>,
     mkg.tensor <[4096, 4096], bf16, gpu:0>)
    -> (mkg.tensor <[B, 4096], bf16, gpu:0>) {
  ^body(x: mkf.field <{d0, d2}, bf16>,
        g: mkf.field <{d2}, bf16>,
        w: mkf.field <{d1, d2}, bf16>):
    // Single pass over d2: both reductions share one load of x
    xf  = mkf.cast (x) : (mkf.field <{d0, d2}, bf16>) -> (mkf.field <{d0, d2}, f32>)
    sq  = mkf.mul (xf, xf) : mkf.field <{d0, d2}, f32>
    ss  = mkf.reduce <add> (sq) reduce {d2} : mkf.field <{d0}, f32>
    xg  = mkf.mul (x, g) : mkf.field <{d0, d2}, bf16>
    acc = mkf.contract (xg, w) reduce {d2} : mkf.field <{d0, d1}, f32>

    // Epilogue (no d2, depends on d2 reductions)
    invk = mkf.const 0.000244140625 : mkf.field <{}, f32>
    eps  = mkf.const 1.0e-5 : mkf.field <{}, f32>
    mean = mkf.mul (ss, invk) : mkf.field <{d0}, f32>
    var  = mkf.add (mean, eps) : mkf.field <{d0}, f32>
    r    = mkf.rsqrt (var) : mkf.field <{d0}, f32>
    sc   = mkf.mul (acc, r) : mkf.field <{d0, d1}, f32>
    out  = mkf.cast (sc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>)
    mkf.yield (out)
}
```

---

## 4. Demand-Driven Task Phase Derivation

Phases are **derived** from the scheduled kernel's SSA DAG rather than written as separate
`prologue {}` / `epilogue {}` regions in `mkf` (so phases can never disagree with the math, and
fusion never has to pick which region to inline into).

Note that the naive rule _"no stream axis ⇒ epilogue"_ is wrong:

1. Loop-invariant inputs/constants (`bias[d1]`, `eps`) lack the stream axis yet run **before** the
   stream (prologue), not after.
2. If a free axis is also a stream axis (`grid [d0], stream [d1, d2]`), `relu(acc)` carries `d1`
   (a stream axis) yet must still run as the `d2` epilogue.
3. Forward-only pass numbering would load weights `w` in Pass 0 of a 2-pass kernel even when `w` is
   only used in Pass 1.

**Exact derivation** for `grid` axes $G$ and ordered `stream` axes $[s_0, \dots, s_{m-1}]$
(outer-to-inner):

1. **Stream level:** each op $u$ belongs to the innermost stream axis present in its operands or
   result (or $-1$ if none).
2. **Reduction depth along stream axis $s$:**
   - Block arguments have `r_depth = 0`.
   - Reduction ops (`ReduceOpInterface`) eliminating $s$ have
     `r_depth(u) = max(r_depth(operands)) + 1`.
   - All other ops have `r_depth(u) = max(r_depth(operands))`.
3. **Demand-driven (ALAP) pass assignment along $s$:**
   - **Prologue:** ops not carrying $s$ with `r_depth == 0`.
   - **Pass $p$ ($p = 0, 1, \dots$):** reductions with `r_depth == p + 1` run in Pass $p$. Each
     $s$-carrying input or pure op is scheduled in the pass(es) of its consumers—so weights used
     only in Pass 1 are never loaded in Pass 0. If an input is consumed in multiple passes,
     `mks.schedule`'s `reuse` policy (`reload` vs `retain` in SMEM) selects how it crosses passes.
   - **Inter-pass $p \to p+1$:** ops not carrying $s$ with $0 < \text{r\_depth} < \text{max\_pass}$
     that feed a later pass.
   - **Epilogue:** ops not carrying $s$ with `r_depth == max_pass` feeding `mkf.yield` (or an outer
     stream level).

---

## 5. Footprints, Cross-SM Events, & Static Trigger Counts

Before `mks.schedule` is attached, an unscheduled `mkf.kernel` spans the whole iteration space (and
whole tensors). Once scheduled, each `grid` tile becomes a Task, and because every `mkf.kernel`
access map binds each tensor dimension to at most one distinct axis (or pinned `0`), every Task's
footprint is an **exact axis-aligned box**—one independent `[lo, hi)` interval per tensor dimension,
with no diagonals, skews, or over-approximation:

- `grid` axis `a` with tile $T_a$: $[g_a T_a,\, \min((g_a + 1) T_a, E_a))$.
- `stream` axis `a` with tile $T_a$: synchronization footprint at `event_wait` is $[0, E_a)$ under
  `wait = task` (the loop itself is still tiled by $T_a$), or
  $[s \cdot T_a,\, \min((s + 1) T_a, E_a))$ under `wait = stream_step`.
- Pinned `0`: $[0, 1)$.

Because box overlap decomposes into independent 1D interval checks per dimension, Obelisk V1
enforces a **Single-Event-Per-Edge Constraint** (each producer Task signals **1** Event coordinate
and each consumer synchronization point polls **1** Event coordinate, with a compile-time constant
trigger count for all symbolic sizes $\ge 1$; see [`EventPlanning.md` §4](EventPlanning.md#tradeoff-on-straddling-tiles-false-waiting-vs-multi-event-polling)
for the false-waiting vs. multi-Event polling tradeoff on non-dividing tile pairs). For a gated
operand written by producer `P` (tile $T_p$) and read by consumer `C` (wait span $T_c$), per
tensor dimension:

| Producer on dim        | Consumer on dim                                 | Extent             | Event span $G$                   | Trigger factor                                                                                 |
| ---------------------- | ----------------------------------------------- | ------------------ | -------------------------------- | ---------------------------------------------------------------------------------------------- |
| Untiled (stream / `0`) | Anything                                        | Any                | Whole dim                        | `1`                                                                                            |
| Tile $T_p$             | Tile $T_c$ with $T_p = m \cdot T_c$ ($m \ge 1$) | Symbolic or static | $T_p$                            | `1` (exact for every $B \ge 1$, including unaligned tails)                                     |
| Tile $T_p$             | Whole dim (`wait = task`)                       | Static $N$         | Whole dim                        | $\lceil N / T_p \rceil$                                                                        |
| Tile $T_p$             | Tile $T_c$ with $T_p \bmod T_c \neq 0$          | Static $N$         | $\text{lcm}(T_p, T_c)$ (or whole dim if $\ge N$) | Interior: $G / T_p$; tail (when $N \bmod G \neq 0$): $\lceil N/T_p \rceil - \lfloor N/G \rfloor (G/T_p)$ |
| Tile $T_p$             | Tile $T_c$ with $T_p \bmod T_c \neq 0$          | Symbolic           | _Rejected (V1)_                  | Tail count would depend on $B$ (relaxable later to host-computed closed form if needed)        |
| Tile $T_p$             | Whole dim                                       | Symbolic           | _Rejected_                       | Fan-in over symbolic axis                                                                      |

Total trigger count = product of per-dimension factors—a **compile-time constant integer** for
every Event family and every value of every symbolic dimension (Criterion 5).

![1D Cross-SM Event Alignment Rules](../../../../docs/assets/EventAlignmentCases.png)

![Combining 1D Event Spans into a 2D Event Family](../../../../docs/assets/Event2DProduct.png)

- **L2-hot K-loop pipelining:** setting `wait = { in 0: stream_step }` on `MatMul2` with
  `MatMul1`'s `d1` tile `128 = 2 × 64` (`MatMul2`'s `d2` tile `64`) yields per-`(ti, tk)` events
  with `trigger_count = 1`. `MatMul2`'s Loader streams `r[ti, tk]` while it is still hot in L2.
- **`mks → mkt` handoff:** parametric **Task families** and **Event families** indexed by grid
  coordinates (never flattened concrete task lists).

---

## 6. Memory & Two-Stage Bufferization (`mks → mkt` Handoff)

`mkg`, `mkf`, and `mks` are **100% value-semantic** (no buffers, no aliasing).

Naively running static arena buffer reuse at `mks → mkt` entry (based on graph-level liveness) is
**unsound in a barrier-free megakernel**: without whole-GPU barriers, Tasks of K3 can start as soon
as their tiles of K2 finish while other Tasks of K2 are still reading K1's buffer, causing a silent
Write-After-Read (WAR) data race (violating Criterion 5).

Bufferization therefore runs in **two stages**:

1. **`mks → mkt` entry (Logical Bufferization, no reuse):** assign one logical HBM buffer
   (`mkt.gbuffer`) per crossing tensor (with zero-copy alias views for contiguous `mkg.reshape`,
   `slice`, `concat`), and build the exact **RAW event graph**. _(For a single intermediate like
   `r`, Stage 1 alone is optimal.)_
2. **Inside `mkt` (Event-Graph-Aware Arena Planning, planned):** compute interference on the
   Task/event partial order, inject explicit **WAR release `mkt.events`** (fired by readers of the
   old occupant, waited on by the next writer's Storer role), compute symbolic arena offsets on the
   host at launch, and verify acyclicity of **(RAW $\cup$ WAR $\cup$ per-SM Task order)**.

---

## 7. Verifier Specification (`verify_scheduled_graph`)

All checks are `O(ops + rank)` structural/algebraic checks in Rust (no SMT solver), run after
`mks.schedule` is attached to every `mkf.kernel` in an `mkg.graph`:

1. **Per-kernel schedule (`mks.schedule`):**
   - **Exact axis partition:** `grid ∪ stream == all_axes`, `grid ∩ stream == ∅` (no missing,
     duplicate, or out-of-bounds axes).
   - **Reductions in `stream` (`reduced ⊆ stream`):** every axis eliminated by a `ReduceOpInterface`
     op (`mkf.contract` or `mkf.reduce`) must sit in `stream` (free axes may also sit in `stream`;
     see §2).
   - **Disjoint output writes (`grid ⊆ common_outputs`):** every `grid` axis must appear in
     **every** yielded `mkf.field`.
   - **Positive extents & tiles:** every static axis extent and every tile size is a static integer
     $> 0$.
   - **Valid `cluster` (if present):** every `cluster` axis is unique, appears in `grid`, has a
     strictly positive CTA count, and evenly divides that axis's `grid` tile size
     (`grid_tile % cluster_size == 0`) so each CTA receives an equal static sub-tile.
   - **Operand policy legality:** every `in <idx>` is in bounds; `wait = { in p: stream_step }`
     requires operand `p` to be gated and carry a consumer `stream` axis matching a producer `grid`
     axis; `reuse = { in p: ... }` requires operand `p` to be consumed in $\ge 2$ passes, and
     `reuse = retain` requires static extents along every retained stream axis.
2. **Graph-level events:** every producer → consumer edge satisfies an accepted row of the §5
   alignment table.

---

## 8. Prior Art & Rejected Alternatives

| Alternative                                              | Why rejected                                                                                                                                            | Criterion |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| TVM TensorIR / MLIR Transform (imperative loop mutation) | Entangles math with schedule and mutates loops in place.                                                                                                | 2, 5, 8   |
| Mirage `threadblock::Graph` (baked tile shapes)          | Bakes `grid_dim`/`forloop_range` into tensor shapes inside the graph.                                                                                   | 2         |
| Helion cross-loop SymPy analysis                         | General subscripts require ~6k LOC symbolic solver + whole-loop barrier fallbacks.                                                                      | 5         |
| HazyResearch `mk-v2` / MPK concrete task lists           | Requires concrete shapes at compile time; cannot verify symbolic `B`.                                                                                   | 5         |
| Duplicating all `mkf` ops into a second scheduled IR     | Doubles parsers/verifiers and adds a 1-to-1 copy pass; attaching `mks.schedule` to `mkf.kernel` achieves strict crate separation with zero duplication. | 2, scope  |
