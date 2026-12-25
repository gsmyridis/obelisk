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
     • Emits exact `mkt.events` (preserving both `task` and `stream_step`
       Events with interior/tail trigger counts — zero raising!)
     • Lowers each kernel to `mkt.tasks` with a sequential tiled body
       (`mkt.for`, `mkt.event_wait`, `mkt.load_tile`, `mkt.mma`, `mkt.tile_*`,
       `mkt.store_tile`, `mkt.event_signal`)
     ──► Verifies Inter-SM Event safety & progress (T4, T5)
  │
  ▼  [Planned] Pass 2: PlanBufferReuse  (Stage-2 HBM Bufferization)
     • Event-graph-aware HBM arena reuse + explicit WAR `mkt.events`s
     • Runs on the clean unspecialized tGraph (before roles/channels exist),
       inserting `wait %ev_war` before `store_tile` and `signal %ev_war`
       after the reader's stream loop so Pass 3 naturally places them in
       `@storer` and `@consumer` with full overlap.
  │
  ▼  Pass 3: WarpSpecialize  (Intra-SM Roles & Channels — Stage B)
     • Partitions each selected `mkt.tasks` body into isolated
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
  or `stream_step`) right away — Stage B only refines the interior of each `mkt.tasks`.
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
| `EventsType` | `mkt.events <[cdiv(B, 128), 32]>` | Value | Parametric cross-SM Event grid handle. |
| `TileType` | `mkt.tile <[128, 128], f32>` | Value | Static on-chip compute/accumulator tile (RF on Hopper, RF/TMEM on Blackwell). |
| `PageType` | `mkt.page <[128, 64], f16>` | **Linear** | Static SMEM tile slot ownership handle (use count == 1). |
| `TokenType` | `mkt.token` | **Linear** | Async transfer/compute completion receipt (use count == 1). |
| `ChannelTxType` | `mkt.tx <4, mkt.page <[128, 64], f16>>` | Value (role-unique) | Producer endpoint of a bounded FIFO channel of depth `4`. |
| `ChannelRxType` | `mkt.rx <4, mkt.page <[128, 64], f16>>` | Value (role-unique) | Consumer endpoint of a bounded FIFO channel of depth `4`. |
| `CoordType` | `mkt.coord` | Value | Parametric integer coordinate (grid tile index or stream step index). |

**Static SMEM shape rule (`CLAUDE.md`):** `mkt.gbuffer` and `mkt.events` may carry symbolic dimensions
(`B`, `cdiv(B, 128)`). `mkt.page` and `mkt.tile` **always** have strictly positive static integer
dimensions.

### Tile Math

The math around `mkt.mma` works on tiles. These ops are pure, mean the same in both stages, and
implement `TileMathOpInterface`, so `WarpSpecialize` moves them into the consumer without looking at
which one it has.

| Op | Meaning |
|---|---|
| `mkt.tile_cast`, `tile_relu`, `tile_silu`, `tile_rsqrt`, `tile_add`, `tile_mul` | Elementwise; the operands have one type |
| `mkt.tile_const <v>` | A tile filled with one constant |
| `mkt.tile_broadcast (s) <dims = [0]>` | `res[m, n] = s[m]`. Says how `s` is indexed; no copy is made |
| `mkt.tile_reduce (t, acc) <op = add, dims = [1]>` | `acc + sum of t over dims`: one step of a streamed reduction |

`mkt.read_page (page) : (page, tile)` (Stage B) reads a page as a tile and hands the page back. It lets
the consumer sum `x^2` over the same page of `x` that the tensor cores are reading, so RMSNorm costs no
extra load.

### Structured Indexing Attributes (Zero Scalar-Op Pattern Matching)

Rather than lowering tile offsets and Event coordinates into unstructured scalar arithmetic ops
(`muli`/`divui`), `mkt` preserves affine coordinate structure directly in attributes:

- **`BoundExpr`:** `Static(n)` (e.g. `32`) or `CdivSym { sym, tile }` (e.g. `cdiv(B, 128)`). Used
  for `mkt.tasks` grid bounds, `mkt.events` bounds, and `mkt.for` trip counts.
- **`DimTriggerCount`:** `Uniform(k)` or `WithTail { interior, tail }` (shared directly from
  `dialect-mks`).
- **`TileOffsetAttr`:** list of per-dimension entries:
  - `Scaled { arg_idx, stride }` — operand coordinate `arg_idx` multiplied by static `stride`
    (e.g. `c0 * 128`).
  - `Zero` — pinned `0` for size-1 broadcast dimensions.
- **`EventCoordAttr`:** list of per-dimension entries:
  - `Div { arg_idx, divisor }` — operand coordinate `arg_idx` divided by static `divisor >= 1`
    (e.g. `c1 / 2` when `T_p = 128` and `T_c = 64`, or `c0 / 1` when `T_p == T_c`).
  - `Zero` — `EventSpan::WholeDim` (single Event along that dimension).
- **`PadFill`:** `zero` | `neg_inf` | `undef` — hardware-neutral padding fill semantics for partial
  edge tiles on `load_tile` / `load_async` (maps to TMA zero-fill or predicated loads in `mkgen`).
- **`RoleKind`:** `loader` | `consumer` | `storer`.

Because every tile offset and Event index is explicit in attributes, the verifier checks
`signal_count == trigger_count` algebraically in `O(rank)` without pattern-matching scalar ops or
invoking an SMT solver (Criteria 1 & 5).

---

## 3. Concrete IR Example: Two-Layer MLP (`MatMul → ReLU → MatMul`)

### Stage A — After `LowerMksToMkt` (Inter-SM tGraph, Unspecialized)

```text
mkt.graph @mlp {
  ^entry(
      x: mkt.gbuffer <[B, 4096], f16, gpu:0>,
      w1: mkt.gbuffer <[4096, 4096], f16, gpu:0>,
      w2: mkt.gbuffer <[4096, 4096], f16, gpu:0>,
      y: mkt.gbuffer <[B, 4096], f16, gpu:0>
  ):
    r = mkt.alloca : mkt.gbuffer <[B, 4096], f16, gpu:0>
    ev_r = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 32]>

    mkt.tasks @k0 (x, w1, r, ev_r) <grid = [cdiv(B, 128), 32]> {
      ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev_r):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) <bound = 64> {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            ta = mkt.load_tile (x, ti, k) <offset = [c0 * 128, c1 * 64], pad = zero>
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w1, k, tj) <offset = [c0 * 64, c1 * 128], pad = zero>
                 : mkt.tile <[64, 128], f16>
            a_nxt = mkt.mma (ta, tb, a_cur) : mkt.tile <[128, 128], f32>
            mkt.yield (a_nxt)
        } : mkt.tile <[128, 128], f32>
        t_f16 = mkt.tile_cast (acc) : mkt.tile <[128, 128], f16>
        t_rel = mkt.tile_relu (t_f16) : mkt.tile <[128, 128], f16>
        mkt.store_tile (t_rel, r, ti, tj) <offset = [c0 * 128, c1 * 128]>
        mkt.event_signal (ev_r, ti, tj) <coord = [c0 / 1, c1 / 1]>
        mkt.yield ()
    }

    mkt.tasks @k1 (r, w2, y, ev_r) <grid = [cdiv(B, 128), 32]> {
      ^body(ti: mkt.coord, tj: mkt.coord, r, w2, y, ev_r):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) <bound = 64> {
          ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
            mkt.event_wait (ev_r, ti, k) <coord = [c0 / 1, c1 / 2]>
            ta = mkt.load_tile (r, ti, k) <offset = [c0 * 128, c1 * 64], pad = zero>
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w2, k, tj) <offset = [c0 * 64, c1 * 128], pad = zero>
                 : mkt.tile <[64, 128], f16>
            a_nxt = mkt.mma (ta, tb, a_cur) : mkt.tile <[128, 128], f32>
            mkt.yield (a_nxt)
        } : mkt.tile <[128, 128], f32>
        t_f16 = mkt.tile_cast (acc) : mkt.tile <[128, 128], f16>
        mkt.store_tile (t_f16, y, ti, tj) <offset = [c0 * 128, c1 * 128]>
        mkt.yield ()
    }
}
```

### Stage B — After `WarpSpecialize` (Intra-SM Roles, Channels, Linear Pages & Tokens)

Inside each `mkt.tasks`, `WarpSpecialize` replaces the sequential body with channel
declarations + three isolated `mkt.role` blocks:

```text
mkt.tasks @k0 (x, w1, r, ev_r) <grid = [cdiv(B, 128), 32]> {
  ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev_r):
    tx_a, rx_a     = mkt.channel : (mkt.tx <4, [128, 64], f16>, mkt.rx <4, [128, 64], f16>)
    tx_b, rx_b     = mkt.channel : (mkt.tx <4, [64, 128], f16>, mkt.rx <4, [64, 128], f16>)
    tx_out, rx_out = mkt.channel : (mkt.tx <2, [128, 128], f16>, mkt.rx <2, [128, 128], f16>)

    mkt.role @loader (ti, tj, x, w1, tx_a, tx_b) <kind = loader, warps = 1, regs = 40> {
      ^entry(ti, tj, x, w1, tx_a, tx_b):
        mkt.for () <bound = 64> {
          ^loop(k: mkt.coord):
            pa0 = mkt.ch_acquire (tx_a) : mkt.page <[128, 64], f16>
            pa1, tok_a = mkt.load_async (x, pa0, ti, k) <offset = [c0 * 128, c1 * 64], pad = zero>
            mkt.ch_push_async (tx_a, pa1, tok_a)

            pb0 = mkt.ch_acquire (tx_b) : mkt.page <[64, 128], f16>
            pb1, tok_b = mkt.load_async (w1, pb0, k, tj) <offset = [c0 * 64, c1 * 128], pad = zero>
            mkt.ch_push_async (tx_b, pb1, tok_b)
            mkt.yield ()
        }
        mkt.role_end
    }

    mkt.role @consumer (rx_a, rx_b, tx_out) <kind = consumer, warps = 8, regs = 232> {
      ^entry(rx_a, rx_b, tx_out):
        acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
        acc = mkt.for (acc0) <bound = 64> {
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

    mkt.role @storer (ti, tj, r, rx_out, ev_r) <kind = storer, warps = 1, regs = 40> {
      ^entry(ti, tj, r, rx_out, ev_r):
        po0 = mkt.ch_pop (rx_out) : mkt.page <[128, 128], f16>
        po1, tok_s = mkt.store_async (po0, r, ti, tj) <offset = [c0 * 128, c1 * 128]>
        po2 = mkt.wait (tok_s, po1)
        mkt.ch_release (rx_out, po2)
        mkt.event_signal (ev_r, ti, tj) <coord = [c0 / 1, c1 / 1]>
        mkt.role_end
    }
    mkt.yield ()
}
```

And in `@k1` (`MatMul2`), `@loader` runs `mkt.event_wait (ev_r, ti, k) <coord = [c0 / 1, c1 / 2]>`
immediately before `ch_acquire (tx_a)` / `load_async (r, ...)`.

---

### Several Products, Side Inputs and the SMEM Budget

A Task family may stream more than one reduction. The gate and up projections of a SwiGLU block share
the pages of `x`, so each step loads three pages, not four, and starts both products before waiting
for either:

```text
a = ch_pop (A);  b1 = ch_pop (Up);  b2 = ch_pop (Gate)
a1, b1', up',   t1 = mma_async (a,  b1, up)
a2, b2', gate', t2 = mma_async (a1, b2, gate)
a3, x              = read_page (a2)               // both products are still running
ss'                = tile_reduce (cast(x)^2, ss) <op = add, dims = [1]>
wait (t1, b1', up');  wait (t2, a3, b2', gate')
```

- **Side inputs.** A tile the epilogue needs, such as the residual `x`, has its own channel of depth 1.
  The loader fills it before the stream starts, so it arrives while the products run.
- **`WarpSpecConfig::smem_budget`.** More channels at the same depth can exceed shared memory. With a
  budget, each Task family lowers the depth of its stream channels until its pages fit, and
  `WarpSpecialize` fails if they do not fit at the smallest depth. The driver passes the target's page
  pool size; `None` keeps the configured depths.

### Structured Tasks

`mkt.gather_rows`, `mkt.decode_attn` and `mkt.argmax_rows` are the whole body of their Task, between its
`event_wait`s and `event_signal`s. Each works on HBM buffers directly, so `WarpSpecialize` leaves it alone:
it has no roles, channels or asynchronous loads, and does not overlap with the Task before or after it.

`StructuredTaskOpInterface::hbm_accesses` lists every buffer the op loads, stores or updates, and which
tile of it, so the verifier checks these ops like any `load_tile` or `store_tile`. An index only known at
run time, such as a cache position, counts as the whole dimension.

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
| `read_page` (while an `mma_async` reads the page) | Shared-memory loads between `wgmma.commit_group` and `wgmma.wait_group` | Shared-memory loads |
| `tile_reduce <op = add, dims = [1]>` | Two lanes sum half a row each; warp shuffles add the halves and pass the sum to the lanes holding that row's products | Target-specific |
| `write_page` + `ch_push` | RF→SMEM swizzled store + `fence.proxy.async` + `full_mbar.arrive()` | TMEM→RF→SMEM (or `tcgen05.st`) + `full_mbar.arrive()` |
| `store_async` + `wait` | `cp.async.bulk.tensor` SMEM→HBM + `cp.async.bulk.wait_group 0` | Same |
| `event_signal` / `event_wait` | `atom.add.release.gpu` / `ld.acquire.gpu` spin-wait in HBM/L2 | Same |
| `decode_attn`, `argmax_rows`, `gather_rows` | Ordinary loads and stores on the consumer warps, with partial results merged through the page pool; one thread waits and signals for the CTA | Same |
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
   - A `mkt.tasks` is either **unspecialized** (zero `mkt.channel`/`mkt.role` ops; uses
     `load_tile`/`store_tile`/`mma`) or **warp-specialized** (only `mkt.channel` + `mkt.role` ops
     plus `mkt.yield ()` at top level). No mixed half-specialized Tasks.
   - Every value is defined before it is used.
2. **T2 — Page and token lifecycle:**
   - Every `mkt.page` and `mkt.token` is used **exactly once**, in the block that defines it.
   - A page is empty after `ch_acquire`, ready after `write_page`, `ch_pop` or `mkt.wait`, being
     filled after `load_async`, and being read after `mma_async` or `store_async`. A page being filled
     can only go to the `mkt.wait` or `ch_push_async` that consumes its token.
   - A page may have several readers at once: another `mma_async` or a `read_page` can use it while it
     is being read. It can be pushed, released or overwritten only when every reader's token has been
     waited for.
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
   - **Events fire:** an Event has one signal op, outside any loop. Its bounds and `DimTriggerCount`s are
     the ones the producer's grid implies. Its producer comes before every waiter in program order,
     so the earliest unfinished family never waits on an unfinished one.
   - **Store before signal:** all stores of a role, including their `mkt.wait`, precede its signals.
   - **Waits cover loads:** a load from a stored buffer needs an earlier `event_wait`, in the same or
     an enclosing scope, on an Event signalled by the role that stored it. If the producer stores
     tiles of `s` and signals `p / q`, a load of tile `t` at coordinate `c` that waits for `c / r`
     is covered when `r * t == q * s`. A load of a whole dimension needs an Event that counts all of the
     dimension's tiles.
   - **In-place updates:** a buffer that an op updates must be a graph input that no other op touches,
     and the Tasks of the family must update disjoint tiles.
5. **T5 — Static SMEM & resource bounds:**
   - Every `mkt.page` and `mkt.tile` has strictly positive static dimensions.
   - Every `mkt.role` has `warps > 0` and `regs > 0`.
   - Every `BoundExpr` static value and `TileOffsetAttr`/`EventCoordAttr` stride/divisor is `> 0`.
