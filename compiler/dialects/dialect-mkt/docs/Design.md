# `mkt` Dialect Design

`mkt` (`mktgraph`) is Obelisk's **target-neutral megakernel execution IR**. It lowers scheduled
[`mkf.kernel`](../../dialect-mkf/docs/Design.md) graphs (verified by
[`dialect-mks`](../../dialect-mks/docs/Design.md)) into an explicit, statically verifiable abstract
machine combining:

- **Inter-SM (MPK `tGraph` upgraded for symbolic shapes):** parametric Task families, parametric
  Event families (RAW data dependencies + future WAR buffer-reuse releases) with compile-time
  constant trigger counts, and logical HBM buffers (`mkt.gbuffer`).
- **Intra-SM (HazyResearch `mk-v2` / CUTLASS 3.x–4.x / Triton warp specialization):** isolated
  `mkt.role` blocks (`loader` / `consumer` / `storer`) with explicit warp counts and register
  budgets, communicating only through bounded FIFO `mkt.channel`s of linear SMEM `mkt.page`s and
  explicit async `mkt.token`s.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md).

---

## 1. Two-Stage Progressive Lowering Inside `dialect-mkt`

Rather than jumping directly from value-semantic `mks` into fully warp-specialized SMEM pipelines
in a single monolithic pass, `dialect-mkt` splits lowering into **progressive, independently
verifiable passes** over the same dialect:

```text
mks (scheduled mkf.kernel + KernelPhases + EventPlan)
  │
  ▼  Pass 1: LowerMksToMkt  (Inter-SM tGraph — Stage A)
     • Allocates 1-to-1 logical HBM buffers (`mkt.gbuffer`)
     • Emits exact `mkt.event_family` (preserving both `task` and `stream_step`
       Events with interior/tail trigger counts — zero raising!)
     • Lowers each kernel to `mkt.task_family` with a sequential tiled body
       (`mkt.for`, `mkt.event_wait`, `mkt.load_tile`, `mkt.mma`, `mkt.tile_*`,
       `mkt.store_tile`, `mkt.event_signal`)
     ──► Verifies Inter-SM Event safety & progress (T4, T5)
  │
  ▼  [Post-Hero 1] Pass 2: PlanBufferReuse  (Stage-2 HBM Bufferization)
     • Event-graph-aware HBM arena reuse + explicit WAR `mkt.event_family`s
     • Runs on the clean unspecialized tGraph (before roles/channels exist),
       inserting `wait %ev_war` before `store_tile` and `signal %ev_war`
       after the reader's stream loop so Pass 3 naturally places them in
       `@storer` and `@consumer` with full overlap.
  │
  ▼  Pass 3: WarpSpecialize  (Intra-SM Roles & Channels — Stage B)
     • Partitions each selected `mkt.task_family` body into isolated
       `@loader`, `@consumer`, `@storer` `mkt.role` blocks (using tunable
       `WarpSpecConfig`: channel depths, per-role warp counts & register budgets)
     • Connects roles via typed bounded FIFO `mkt.channel`s moving linear
       `mkt.page`s and async `mkt.token`s (`load_async` → `ch_push_async`,
       `mma_async` → `wait`, `store_async` → `wait` → `event_signal`)
     ──► Verifies full Inter-SM + Intra-SM safety & progress (T1–T5)
  │
  ▼  mkgen → Mojo  (Target-locked codegen + persistent runtime)
     • Maps `mkt.channel` to circular SMEM rings or a shared physical SMEM page
       pool (Ada-MK / `mk-v2` style), `mkt.tile` to RF (Hopper) or TMEM
       (Blackwell), `load_async`/`ch_push_async` to TMA + `mbarrier`,
       `mma_async` to WGMMA/`tcgen05`, and assigns Tasks to SMs.
```

**Why Stage A + Stage B inside one `dialect-mkt` crate?**
- **Criterion 1 (No raising):** Stage A emits the *exact* `Event` family from `EventPlan` (`task`
  or `stream_step`) right away — Stage B only refines the interior of each `mkt.task_family`.
- **Clean WAR bufferization:** Stage-2 HBM buffer reuse works on plain `load_tile` / `store_tile`
  without touching channels, pages, or roles.
- **Selective warp specialization:** Small/memory-bound kernels can stay unspecialized (single
  sequential body) while compute-heavy GEMM tasks run through `WarpSpecialize`; toggling
  `WarpSpecialize` also gives a clean ablation baseline for Criterion 8.

---

## 2. Types & Attributes

### Types

| Type | Syntax | Linearity | Meaning |
|---|---|---|---|
| `GBufferType` | `mkt.gbuffer <[B, 4096], f16, gpu:0>` | Value | Logical HBM buffer handle (may carry symbolic dims). |
| `EventType` | `mkt.event <[cdiv(B, 128), 32]>` | Value | Parametric cross-SM Event family handle. |
| `TileType` | `mkt.tile <[128, 128], f32>` | Value | Static on-chip compute/accumulator tile (RF on Hopper, RF/TMEM on Blackwell). |
| `PageType` | `mkt.page <[128, 64], f16>` | **Linear** | Static SMEM tile slot ownership handle (use count == 1). |
| `TokenType` | `mkt.token` | **Linear** | Async transfer/compute completion receipt (use count == 1). |
| `ChannelTxType` | `mkt.tx <4, mkt.page <[128, 64], f16>>` | Value (role-unique) | Producer endpoint of a bounded FIFO channel of depth `4`. |
| `ChannelRxType` | `mkt.rx <4, mkt.page <[128, 64], f16>>` | Value (role-unique) | Consumer endpoint of a bounded FIFO channel of depth `4`. |
| `CoordType` | `mkt.coord` | Value | Parametric integer coordinate (grid tile index or stream step index). |

**Static SMEM shape rule (`CLAUDE.md`):** `mkt.gbuffer` and `mkt.event` may carry symbolic dimensions
(`B`, `cdiv(B, 128)`). `mkt.page` and `mkt.tile` **always** have strictly positive static integer
dimensions.

### Structured Indexing Attributes (Zero Scalar-Op Pattern Matching)

Rather than lowering tile offsets and Event coordinates into unstructured scalar arithmetic ops
(`muli`/`divui`), `mkt` preserves affine coordinate structure directly in attributes:

- **`BoundExpr`:** `Static(n)` (e.g. `32`) or `CdivSym { sym, tile }` (e.g. `cdiv(B, 128)`). Used
  for `mkt.task_family` grid bounds, `mkt.event_family` bounds, and `mkt.for` trip counts.
- **`DimTrigger`:** `Uniform(k)` or `WithTail { interior, tail }`. Mirrors
  `dialect_mks::DimTriggerFactor` 1-to-1.
- **`TileOffsetAttr`:** list of per-dimension entries:
  - `Scaled { arg_idx, stride }` — operand coordinate `arg_idx` multiplied by static `stride`
    (e.g. `c0 * 128`).
  - `Zero` — pinned `0` for size-1 broadcast dimensions.
- **`EventCoordAttr`:** list of per-dimension entries:
  - `Div { arg_idx, divisor }` — operand coordinate `arg_idx` divided by static `divisor >= 1`
    (e.g. `c1 / 2` when `T_p = 128` and `T_c = 64`, or `c0 / 1` when `T_p == T_c`).
  - `Zero` — `EventSpan::WholeDim` (single Event along that dimension).
- **`OobFill`:** `zero` | `neg_inf` | `undef` — hardware-neutral out-of-bounds fill semantics on
  `load_tile` / `load_async` (maps to TMA zero-fill or predicated loads in `mkgen`).
- **`RoleKind`:** `loader` | `consumer` | `storer`.

Because every tile offset and Event index is explicit in attributes, the verifier checks
`signal_count == trigger_count` algebraically in `O(rank)` without pattern-matching scalar ops or
invoking an SMT solver (Criteria 1 & 5).

---

## 3. Concrete Hero 1 IR (`MatMul → ReLU → MatMul`)

### Stage A — After `LowerMksToMkt` (Inter-SM tGraph, Unspecialized)

```text
mkt.graph @mlp (
    x: mkt.gbuffer <[B, 4096], f16, gpu:0>,
    w1: mkt.gbuffer <[4096, 4096], f16, gpu:0>,
    w2: mkt.gbuffer <[4096, 4096], f16, gpu:0>,
    y: mkt.gbuffer <[B, 4096], f16, gpu:0>
) {
  ^entry(x, w1, w2, y):
    r = mkt.alloca : mkt.gbuffer <[B, 4096], f16, gpu:0>
    ev_r = mkt.event_family <[cdiv(B, 128), 32], trigger = [uniform(1), uniform(1)]>

    mkt.task_family @k0 (x, w1, r, ev_r) grid = [cdiv(B, 128), 32] {
      ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev_r):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) bound = 64 {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            ta = mkt.load_tile (x, ti, k) [offset = [c0 * 128, c1 * 64], oob = zero]
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w1, k, tj) [offset = [c0 * 64, c1 * 128], oob = zero]
                 : mkt.tile <[64, 128], f16>
            a_nxt = mkt.mma (ta, tb, a_cur) : mkt.tile <[128, 128], f32>
            mkt.yield (a_nxt)
        } : mkt.tile <[128, 128], f32>
        t_f16 = mkt.tile_cast (acc) : mkt.tile <[128, 128], f16>
        t_rel = mkt.tile_relu (t_f16) : mkt.tile <[128, 128], f16>
        mkt.store_tile (t_rel, r, ti, tj) [offset = [c0 * 128, c1 * 128]]
        mkt.event_signal (ev_r, ti, tj) [coord = [c0 / 1, c1 / 1]]
        mkt.yield ()
    }

    mkt.task_family @k1 (r, w2, y, ev_r) grid = [cdiv(B, 128), 32] {
      ^body(ti: mkt.coord, tj: mkt.coord, r, w2, y, ev_r):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) bound = 64 {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            mkt.event_wait (ev_r, ti, k) [coord = [c0 / 1, c1 / 2]]
            ta = mkt.load_tile (r, ti, k) [offset = [c0 * 128, c1 * 64], oob = zero]
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w2, k, tj) [offset = [c0 * 64, c1 * 128], oob = zero]
                 : mkt.tile <[64, 128], f16>
            a_nxt = mkt.mma (ta, tb, a_cur) : mkt.tile <[128, 128], f32>
            mkt.yield (a_nxt)
        } : mkt.tile <[128, 128], f32>
        t_f16 = mkt.tile_cast (acc) : mkt.tile <[128, 128], f16>
        mkt.store_tile (t_f16, y, ti, tj) [offset = [c0 * 128, c1 * 128]]
        mkt.yield ()
    }
}
```

### Stage B — After `WarpSpecialize` (Intra-SM Roles, Channels, Linear Pages & Tokens)

Inside each `mkt.task_family`, `WarpSpecialize` replaces the sequential body with channel
declarations + three isolated `mkt.role` blocks:

```text
mkt.task_family @k0 (x, w1, r, ev_r) grid = [cdiv(B, 128), 32] {
  ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev_r):
    tx_a, rx_a     = mkt.channel <depth = 4, elem = mkt.page <[128, 64], f16>>
    tx_b, rx_b     = mkt.channel <depth = 4, elem = mkt.page <[64, 128], f16>>
    tx_out, rx_out = mkt.channel <depth = 2, elem = mkt.page <[128, 128], f16>>

    mkt.role @loader (ti, tj, x, w1, tx_a, tx_b) [kind = loader, warps = 1, regs = 40] {
      ^entry(ti, tj, x, w1, tx_a, tx_b):
        mkt.for () bound = 64 {
          ^loop(k: mkt.coord):
            pa0 = mkt.ch_acquire (tx_a) : mkt.page <[128, 64], f16>
            pa1, tok_a = mkt.load_async (x, pa0, ti, k) [offset = [c0 * 128, c1 * 64], oob = zero]
            mkt.ch_push_async (tx_a, pa1, tok_a)

            pb0 = mkt.ch_acquire (tx_b) : mkt.page <[64, 128], f16>
            pb1, tok_b = mkt.load_async (w1, pb0, k, tj) [offset = [c0 * 64, c1 * 128], oob = zero]
            mkt.ch_push_async (tx_b, pb1, tok_b)
            mkt.yield ()
        }
        mkt.role_end
    }

    mkt.role @consumer (rx_a, rx_b, tx_out) [kind = consumer, warps = 8, regs = 232] {
      ^entry(rx_a, rx_b, tx_out):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) bound = 64 {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            pa0 = mkt.ch_pop (rx_a) : mkt.page <[128, 64], f16>
            pb0 = mkt.ch_pop (rx_b) : mkt.page <[64, 128], f16>
            pa1, pb1, a_nxt, tok_m = mkt.mma_async (pa0, pb0, a_cur)
            pa2, pb2, a_rdy = mkt.wait (tok_m, pa1, pb1, a_nxt)
            mkt.ch_release (rx_a, pa2)
            mkt.ch_release (rx_b, pb2)
            mkt.yield (a_rdy)
        } : mkt.tile <[128, 128], f32>
        t_f16 = mkt.tile_cast (acc) : mkt.tile <[128, 128], f16>
        t_rel = mkt.tile_relu (t_f16) : mkt.tile <[128, 128], f16>
        po0 = mkt.ch_acquire (tx_out) : mkt.page <[128, 128], f16>
        po1 = mkt.write_page (t_rel, po0)
        mkt.ch_push (tx_out, po1)
        mkt.role_end
    }

    mkt.role @storer (ti, tj, r, rx_out, ev_r) [kind = storer, warps = 1, regs = 40] {
      ^entry(ti, tj, r, rx_out, ev_r):
        po0 = mkt.ch_pop (rx_out) : mkt.page <[128, 128], f16>
        po1, tok_s = mkt.store_async (po0, r, ti, tj) [offset = [c0 * 128, c1 * 128]]
        po2 = mkt.wait (tok_s, po1)
        mkt.ch_release (rx_out, po2)
        mkt.event_signal (ev_r, ti, tj) [coord = [c0 / 1, c1 / 1]]
        mkt.role_end
    }
    mkt.yield ()
}
```

And in `@k1` (`MatMul2`), `@loader` runs `mkt.event_wait (ev_r, ti, k) [coord = [c0 / 1, c1 / 2]]`
immediately before `ch_acquire (tx_a)` / `load_async (r, ...)`.

---

## 4. Target-Neutral Hardware Lowering Contract (Criterion 7)

Every `mkt` op has an explicit, documented lowering in `mkgen`:

| `mkt` construct | Hopper (`sm_90`) lowering | Blackwell (`sm_100`) lowering |
|---|---|---|
| `mkt.channel <D, page>` | `D`-slot SMEM ring (or pooled SMEM) + `D` `full_mbar` + `D` `empty_mbar` | Same (+ CTA-pair cluster `mbarrier` if 2-CTA) |
| `ch_acquire` | `empty_mbar[stage].wait(phase)` | Same |
| `load_async` + `ch_push_async` | `full_mbar[stage].expect_tx(bytes)` + `cp.async.bulk.tensor` targeting `full_mbar[stage]` | Same (`tcgen05` / TMA) |
| `ch_pop` | `full_mbar[stage].wait(phase)` | Same |
| `ch_release` | `empty_mbar[stage].arrive()` | Same |
| `mma_async` + `wait` | `wgmma.mma_async` + `wgmma.commit_group` + `wgmma.wait_group 0` (accum in RF) | `tcgen05.mma` + `tcgen05.commit` + `mbar.wait` (accum in TMEM) |
| `write_page` + `ch_push` | RF→SMEM swizzled store + `fence.proxy.async` + `full_mbar.arrive()` | TMEM→RF→SMEM (or `tcgen05.st`) + `full_mbar.arrive()` |
| `store_async` + `wait` | `cp.async.bulk.tensor` SMEM→HBM + `cp.async.bulk.wait_group 0` | Same |
| `event_signal` / `event_wait` | `atom.add.release.gpu` / `ld.acquire.gpu` spin-wait in HBM/L2 | Same |
| `mkt.role (warps, regs)` | Warp-group specialization + `setmaxnreg.inc` / `setmaxnreg.dec` | Same |

---

## 5. Static Safety & Progress Verifier (`verify_mkt_graph`, Criterion 5)

The checks need no SMT solver and hold for every symbolic dimension `>= 1`. They assume that every
CTA of the megakernel is resident at the same time, and that each CTA runs its Task families in
program order. The launcher must guarantee the first; code generation must guarantee the second.

1. **T1 — Role isolation & channel exclusivity:**
   - Every `mkt.role` uses no SSA value defined outside its own body (explicit walk, since Pliron's
     `IsolatedFromAboveInterface` is declarative).
   - Every `mkt.channel`'s `tx` endpoint is passed to **exactly one** role and its `rx` endpoint to
     **exactly one different** role.
   - A `mkt.task_family` is either **unspecialized** (zero `mkt.channel`/`mkt.role` ops; uses
     `load_tile`/`store_tile`/`mma`) or **warp-specialized** (only `mkt.channel` + `mkt.role` ops
     plus `mkt.yield ()` at top level). No mixed half-specialized Tasks.
   - Every value is defined before it is used.
2. **T2 — Page and token lifecycle:**
   - Every `mkt.page` and `mkt.token` is used **exactly once**, in the block that defines it.
   - A page is empty after `ch_acquire`, ready after `write_page`, `ch_pop` or `mkt.wait`, and in
     flight after a `*_async` op. Only a ready page can be read, pushed or released. An in-flight
     page can only go to the `mkt.wait` or `ch_push_async` that consumes its own token.
   - `mkt.wait` carries exactly the values its token guards. The accumulator tile returned by
     `mma_async` cannot be used before that wait.
   - Pages leave a channel endpoint in the order they were taken, as in the ring buffer.
3. **T3 — Roles always finish:**
   - Roles block only on channels with one producer and one consumer, so whether they finish does
     not depend on how they interleave. The verifier finds one complete schedule by running the
     channel ops of all roles.
   - Loops that exchange pages must have equal trip counts, and one iteration must leave every
     channel as it found it. By induction this covers any trip count, including symbolic ones.
   - Every channel is empty when all roles have finished.
4. **T4 — HBM reads see finished data, and Events fire:**
   - **One writer:** a buffer (intermediate or graph output) has one store op, outside any loop. Its
     tiles cover the buffer exactly once. A Task family cannot load from a buffer it stores to, and
     an `mkt.alloca` that is loaded must be stored.
   - **Events fire:** an Event has one signal op, outside any loop. Its bounds and `DimTrigger`s are
     the ones the producer's grid implies. Its producer comes before every waiter in program order,
     so the earliest unfinished family never waits on an unfinished one.
   - **Store before signal:** all stores of a role, including their `mkt.wait`, precede its signals.
   - **Waits cover loads:** a load from a stored buffer needs an earlier `event_wait`, in the same or
     an enclosing scope, on an Event signalled by the role that stored it. If the producer stores
     tiles of `s` and signals `p / q`, a load of tile `t` at coordinate `c` that waits for `c / r`
     is covered when `r * t == q * s`.
5. **T5 — Static SMEM & resource bounds:**
   - Every `mkt.page` and `mkt.tile` has strictly positive static dimensions.
   - Every `mkt.role` has `warps > 0` and `regs > 0`.
   - Every `BoundExpr` static value and `TileOffsetAttr`/`EventCoordAttr` stride/divisor is `> 0`.

---

## 6. Hero 1 Implementation Milestones

- **M1 — Crate, Types & Attributes:** add `dialect-mkt` to workspace; implement `GBufferType`,
  `EventType`, `TileType`, `PageType`, `TokenType`, `ChannelTxType`, `ChannelRxType`, `CoordType`
  and `BoundExpr`, `DimTrigger`, `TileOffsetAttr`, `EventCoordAttr`, `OobFill`, `RoleKind` with
  parse/print round-trips and verification.
- **M2 — Operations (Stage A & Stage B):** implement all inter-SM (`mkt.graph`, `mkt.alloca`,
  `mkt.event_family`, `mkt.task_family`, `mkt.event_wait`, `mkt.event_signal`), control flow
  (`mkt.for`, `mkt.yield`), Stage A tile ops (`mkt.load_tile`, `mkt.store_tile`, `mkt.tile_zero`,
  `mkt.mma`, `mkt.tile_cast`, `mkt.tile_relu`), and Stage B role/channel/async ops (`mkt.channel`,
  `mkt.role`, `mkt.role_end`, `mkt.ch_acquire`, `mkt.ch_push`, `mkt.ch_push_async`, `mkt.ch_pop`,
  `mkt.ch_release`, `mkt.load_async`, `mkt.store_async`, `mkt.mma_async`, `mkt.write_page`,
  `mkt.wait`).
- **M3 — Target-Neutral Static Verifiers (`verify.rs`):** implement `verify_mkt_graph` covering
  `T1–T5` (both Stage A unspecialized and Stage B warp-specialized graphs) with targeted negative
  tests catching every named hazard (leaked/double-used page, dropped token, role escape, channel
  deadlock, wrong trigger count, uncovered load, signal-before-wait).
- **M4 — Lowering Passes & Hero 1 End-to-End:** implement `LowerMksToMkt` (Stage A) and
  `WarpSpecialize` (Stage B with tunable `WarpSpecConfig`), plus full Hero 1 pipeline test:
  `mkg → LowerMkgToMkf → FuseKernels → ScheduleKernels → LowerMksToMkt → verify (Stage A) →
   round-trip → WarpSpecialize → verify (Stage B) → round-trip` (covering both `stream_step` and
  `task` wait).
