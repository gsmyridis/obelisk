# `mkt` Dialect Design

`mkt` (`mktgraph`) describes the program that the SMs run. It lowers the scheduled
[`mkf.kernel`](../../dialect-mkf/docs/Design.md)s that [`mks`](../../dialect-mks/docs/Design.md) has
verified to Tasks, Events and HBM buffers on a **target-neutral abstract machine**, and proves that the
result is free of races and deadlocks.

- **Between SMs:** grids of Tasks (`mkt.tasks`), grids of Events (`mkt.events`) with constant trigger counts,
  and logical HBM buffers (`mkt.gbuffer`). This is the task graph of MPK, extended to symbolic shapes.
- **Inside an SM:** isolated `mkt.role` blocks (`loader`, `consumer`, `storer`) with a warp count and a register
  budget each. They share data only through bounded FIFO `mkt.channel`s that move SMEM `mkt.page`s. This is
  warp specialization as in HazyResearch's mk-v2, CUTLASS and Triton.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). "Criterion N" refers to the numbered design
criteria in [`CLAUDE.md`](../../../../CLAUDE.md). The crate documentation in [`src/lib.rs`](../src/lib.rs)
lists every op and maps the source files.

---

## 1. Two Stages in One Dialect

```text
mks: scheduled mkf.kernels, with their phases and EventPlan
  │
  ▼  lower_mks_to_mkt                                               ──► Stage A
     • one HBM buffer per tensor (mkt.alloca for those between kernels)
     • one mkt.events per gated edge, with the trigger counts of the EventPlan
     • one mkt.tasks per kernel or structured op, with a sequential body
  │
  ▼  planned: buffer reuse
     • buffers whose lifetimes do not overlap share memory, kept safe by release Events
  │
  ▼  warp_specialize_graph                                          ──► Stage B
     • splits each sequential body into a loader, a consumer and a storer
     • connects them by channels of pages, and makes transfers and MMAs asynchronous
  │
  ▼  split_reductions, called by mkgen with the target's number of SMs
     • shares the reduction of a Task among idle SMs: Partial Tasks and a Task that merges them
  │
  ▼  mkgen: instructions of one GPU, assignment of Tasks to SMs, Mojo source
```

`lower_mks_to_mkt`, `warp_specialize_graph` and `split_reductions` all run the verifier (§5) on their result.

**Why two stages, and why in one dialect?**

- **No raising (Criterion 1).** Stage A already has the final Events, buffers and tile accesses. Stage B only
  refines the inside of each `mkt.tasks`.
- **Buffer reuse is simpler before roles exist.** The planned pass will see plain `load_tile` and `store_tile`
  ops. A release Event that it adds is placed into the right role by `warp_specialize_graph`.
- **Specialization is optional per Task.** Structured ops stay in Stage A, and so can small kernels. A graph
  without specialization is also the baseline to measure the pass against (Criterion 8). `mkgen` decides
  which forms it can emit.

---

## 2. Types & Attributes

### Types

| Rust type | Syntax | Meaning |
|---|---|---|
| `HbmBufferType` | `mkt.gbuffer <[B, 4096], f16, gpu:0>` | A logical HBM buffer |
| `EventsType` | `mkt.events <[cdiv(B, 128), 32]>` | A grid of Events |
| `CoordType` | `mkt.coord` | A coordinate of a Task in its grid, or a stream step |
| `TileType` | `mkt.tile <[128, 128], f32>` | A tile on the SM: in registers on Hopper, in registers or TMEM on Blackwell |
| `PageType` | `mkt.page <[128, 64], f16>` | **Linear.** The right to use one SMEM page |
| `TokenType` | `mkt.token` | **Linear.** The receipt of an asynchronous transfer or MMA |
| `ChannelTxType` | `mkt.tx <4, [128, 64], f16>` | The producer's end of a channel with 4 pages |
| `ChannelRxType` | `mkt.rx <4, [128, 64], f16>` | The consumer's end |

A value of a **linear** type is used exactly once.

**Shape rule:** buffers and grids of Events may have symbolic sizes. Tiles and pages are always static.

### Attributes for Indexing

Offsets and Event coordinates are attributes, not arithmetic ops such as `muli` and `divui`. So the verifier
and `mkgen` read them directly and never have to recognize a pattern of scalar ops (Criterion 1).

| Rust type | Syntax | Meaning |
|---|---|---|
| `BoundExpr` | `32`, `cdiv(B, 128)` | A number of tiles. Used for the grid of `mkt.tasks`, the shape of `mkt.events` and the trip count of `mkt.for` |
| `TileOffsetAttr` | `[c0 * 128, 0]`, `[c0, c1 * 64]` | Where a tile starts in each buffer dimension: a coordinate operand times a stride, 0 for a dimension of size 1, or a position that `mkt.read_index` read, without a stride |
| `EventCoordAttr` | `[c0 / 1, c1 / 2]` | Which Event along each dimension: a coordinate operand divided by a constant, or 0 if one Event covers the dimension |
| `TriggerCountsAttr` | `[uniform(1), with_tail(2, 1)]` | How many signals an Event takes, per dimension: the same everywhere, or fewer for the last Event |

What a load reads past the end of the buffer is zero, in the last tile of an axis whose size is not a multiple
of the tile size. A sum ignores zeros. A maximum would need another fill.

### Tile Math

The math around `mkt.mma` works on tiles. These ops are pure, mean the same in both stages, and
implement `TileMathOpInterface`, so `warp_specialize_graph` moves them into the consumer without a case for each.

| Op | Meaning |
|---|---|
| `mkt.tile_cast`, `tile_relu`, `tile_silu`, `tile_rsqrt`, `tile_add`, `tile_mul`, `tile_min`, `tile_max` | Elementwise; the operands have one type |
| `mkt.tile_const <v>` | A tile filled with one constant |
| `mkt.tile_broadcast (s) <dims = [0]>` | `res[m, n] = s[m]`. Says how `s` is indexed; no copy is made |
| `mkt.tile_reduce (t, acc) <op = add, dims = [1]>` | `acc + sum of t over dims`: one step of a streamed reduction |

`mkt.read_index (ids, b) <offset = [c0 * 1]>` reads one integer, a `mkt.coord`, that a later load uses as a
position. So a Task can take its tiles from the weights of an expert that the router picked. It may only say where a
load reads: an Event coordinate or the place of a store that depended on it could not be checked.

`mkt.read_page (page) : (page, tile)` (Stage B) reads a page as a tile and hands the page back. It lets
the consumer sum `x^2` over the same page of `x` that the tensor cores are reading, so RMSNorm costs no
extra load.

---

## 3. Concrete IR Example: Two-Layer MLP (`MatMul → ReLU → MatMul`)

The listings leave out the types of some block arguments and results.
[`two_layer.mkt`](../src/verify/testdata/two_layer.mkt) is a similar graph that the parser accepts.

### Stage A: after `lower_mks_to_mkt`

```text
mkt.graph @mlp <inputs = 3> {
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
            ta = mkt.load_tile (x, ti, k) <offset = [c0 * 128, c1 * 64]>
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w1, k, tj) <offset = [c0 * 64, c1 * 128]>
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
            ta = mkt.load_tile (r, ti, k) <offset = [c0 * 128, c1 * 64]>
                 : mkt.tile <[128, 64], f16>
            tb = mkt.load_tile (w2, k, tj) <offset = [c0 * 64, c1 * 128]>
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

### Stage B: after `warp_specialize_graph`

The sequential body becomes channels and three roles:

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
            pa1, tok_a = mkt.load_async (x, pa0, ti, k) <offset = [c0 * 128, c1 * 64]>
            mkt.ch_push_async (tx_a, pa1, tok_a)

            pb0 = mkt.ch_acquire (tx_b) : mkt.page <[64, 128], f16>
            pb1, tok_b = mkt.load_async (w1, pb0, k, tj) <offset = [c0 * 64, c1 * 128]>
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

In `@k1` the loader runs `mkt.event_wait (ev_r, ti, k) <coord = [c0 / 1, c1 / 2]>` in every step, before it
loads from `r`.

### Several Products, Side Inputs and the SMEM Budget

A Task may stream more than one reduction. The gate and up projections of a SwiGLU block share the pages
of `x`, so each step loads three pages, not four, and starts both products before it waits for either:

```text
a = ch_pop (A);  b1 = ch_pop (Up);  b2 = ch_pop (Gate)
a1, b1', up',   t1 = mma_async (a,  b1, up)
a2, b2', gate', t2 = mma_async (a1, b2, gate)
a3, x              = read_page (a2)               // both products are still running
ss'                = tile_reduce (cast(x)^2, ss) <op = add, dims = [1]>
wait (t1, b1', up');  wait (t2, a3, b2', gate')
```

- **Side inputs.** A tile the epilogue needs, such as the residual `x`, has its own channel of depth 1.
  The loader fills it after its last stream load. The consumer then still has the steps in the stream
  channels to do, which hides the latency. Filling it first would be worse on a target whose loader runs
  ahead into the next Task: that page is in use until the epilogue is done, and the loader would wait for it
  with the stream channels empty.
  A bias is a 1D tile, `[n]`, that `tile_broadcast` with `dims = [1]` repeats along the rows. Split Tasks
  accept both kinds: the merge loads the tile of the result, or its columns.
- **Computed left operands.** If the left operand of a product is not a loaded tile but computed from some in the
  same step, such as `x` times the gains of a norm, there is no page to start `mma_async` on. The consumer then
  keeps the `mkt.mma` of Stage A: it reads the pages as tiles, computes, and multiplies.
- **`WarpSpecializeConfig::smem_budget`.** Many deep channels can exceed SMEM. With a budget, each Task gets
  the deepest stream channels whose pages fit, up to the configured depth. If depth 1 does not fit either,
  `warp_specialize_graph` fails. The driver passes the size of the target's page pool, and `None` means no limit.

### Structured Tasks

`mkt.gather_rows`, `mkt.decode_attn`, `mkt.argmax_rows` and `mkt.top_k_softmax_rows` are the whole body of their Task, apart from its
waits and signals. They read and write HBM buffers directly. `warp_specialize_graph` leaves them alone, so they
have no roles, channels or asynchronous loads, and do not overlap with the Task before or after them.

`StructuredTaskOpInterface::hbm_accesses` lists every buffer that the op loads, stores or updates, and which
tile of it, so the verifier treats them like any `load_tile` or `store_tile`. An index that is only known at
run time, such as a cache position, counts as the whole dimension.

### Tasks Without a Matrix Product

A kernel that only adds up an axis or does elementwise math stays in Stage A too: warp specialization
overlaps loads with the tensor cores, and these Tasks do not use them. The sum over the experts of a row is
one.

### Shared Tasks: `split_reductions`

With a small batch there are fewer Tasks than SMs. `split_reductions` then turns a grid of Tasks into two:

```text
@k       <grid = [M, N]>       loads, reduces, finishes and signals

@k_parts <grid = [M, N, S]>    part s reduces its share, stores the partial result, signals its Task's Event
@k_merge <grid = [M, N]>       waits for all S parts, adds them in the order 0..S, finishes and signals
```

Both halves say `split_from @k`, which is how `mkgen` knows that they belong together.

- **Split-K** shares the stream loop of a matrix product. Part `s` runs steps `s * n .. (s + 1) * n`. The last part
  may reach past the end, where a page is all zeros, unless the loop waits for Events. And
  `mkt.part_step` computes the step of the whole Task from `s` and the step of the part. Partial results are
  `f32`, and the epilogue runs in the merge.
- **Split-KV** shares the cached tokens of `mkt.decode_attn`, as `mkt.decode_attn_part` and
  `mkt.decode_attn_merge`.
- **Split-Argmax** shares the columns of a row of `mkt.argmax_rows`, as `mkt.argmax_part` and
  `mkt.argmax_merge`. Each part stores the value and the column
  of its largest element, and the merge picks the largest. The smaller column wins a tie, so the result is
  that of the whole Task. `SplitConfig` limits the number of parts and the columns of each from below.
- The partial results are an ordinary `mkt.alloca` and the counters an ordinary `mkt.events`, so the verifier
  covers them like everything else.
- The pass needs the number of SMs, a number of the target. The IR it produces names no hardware.

---

## 4. Hardware Lowering Contract (Criterion 7)

Every `mkt` op is defined by what it does, and has a documented lowering in `mkgen`. `mkgen` targets
both.

| `mkt` construct | Hopper (`sm_90`) lowering | Blackwell (`sm_100`) lowering |
|---|---|---|
| `mkt.channel <D, page>` | `D`-slot SMEM ring (or pooled SMEM) + `D` `full_mbar` + `D` `empty_mbar` | Same |
| `ch_acquire` | `empty_mbar[stage].wait(phase)` | Same |
| `load_async` + `ch_push_async` | `full_mbar[stage].expect_tx(bytes)` + `cp.async.bulk.tensor` targeting `full_mbar[stage]` | Same |
| `ch_pop` | `full_mbar[stage].wait(phase)` | Same |
| `ch_release` | `empty_mbar[stage].arrive()` | `tcgen05.commit` arrives on `empty_mbar[stage]` once the products that read the page are done |
| `mma_async` + `wait` | `wgmma.mma_async` + `wgmma.commit_group` + `wgmma.wait_group 0` (accum in RF) | `tcgen05.mma` + `tcgen05.commit` + `mbar.wait` (accum in TMEM), issued by one thread of a service warp. The hardware arrives at the `mbarrier` |
| `read_page` (while an `mma_async` reads the page) | Shared-memory loads between `wgmma.commit_group` and `wgmma.wait_group` | Shared-memory loads. The reading threads arrive on `empty_mbar` too |
| `tile_reduce <op = add, dims = [1]>` | Two lanes sum half a row each; warp shuffles add the halves and pass the sum to the lanes holding that row's products | The same with 64 rows. With 128, each lane sums the row that it holds products of |
| `write_page` + `ch_push` | RF→SMEM swizzled store + `fence.proxy.async` + `full_mbar.arrive()` | TMEM→RF (`tcgen05.ld`), 32 columns at a time, then as on Hopper |
| `store_async` + `wait` | `cp.async.bulk.tensor` SMEM→HBM + `cp.async.bulk.wait_group 0` | Same |
| `event_signal` / `event_wait` | `atom.add.release.gpu` / `ld.acquire.gpu` spin-wait in HBM/L2 | Same |
| `decode_attn`, `argmax_rows`, `gather_rows` | Ordinary loads and stores on the consumer warps, with partial results merged through the page pool; one thread waits and signals for the CTA | Same |
| `mkt.role (warps, regs)` | Warp-group specialization + `setmaxnreg.inc` / `setmaxnreg.dec` | Warp-group specialization. All threads get the largest budget, at most 256 |

---

## 5. Static Safety & Progress Verifier (`verify_mkt_graph`)

The checks need no solver and hold for every symbolic size of at least 1 (Criterion 5). They rest on two
assumptions. All CTAs of the megakernel are resident at the same time, which the launcher must guarantee. And
each SM runs its Tasks of one `mkt.tasks` before those of the next, which code generation must guarantee.

1. **T1: Roles are isolated, and each end of a channel has one owner.**
   - A role uses no value that is defined outside of it.
   - The `tx` end of a channel is passed to exactly one role, and the `rx` end to exactly one other role.
   - An `mkt.tasks` is either wholly in Stage A, or has only channels, roles and a final `mkt.yield` at its top
     level.
   - Every value is defined before it is used.
2. **T2: Pages and tokens have a strict life cycle.**
   - Every page and token is used exactly once, in the block that defines it.
   - A page is empty after `ch_acquire`, ready after `write_page`, `ch_pop` or `wait`, being filled after
     `load_async`, and being read after `mma_async` or `store_async`. A page that is being filled can only go
     to the `wait` or `ch_push_async` that takes its token.
   - A page may have several readers: another `mma_async` or a `read_page` can use it while it is being read. It
     can be pushed or released only after the token of every reader has been waited for.
   - `mkt.wait` carries exactly the values that its token frees. The accumulator that `mma_async` returns
     cannot be used before that wait.
   - Pages go back to an end of a channel in the order in which they were taken, as in a ring buffer.
3. **T3: Roles always finish.**
   - Each channel has one producer and one consumer, so whether the roles finish does not depend on how they
     interleave. The verifier runs the channel ops of all roles in one order and sees whether they get
     to the end.
   - Loops that exchange pages must have equal trip counts, and one step must leave every channel as it
     found it. By induction this covers every trip count, also a symbolic one.
   - Every channel is empty when all roles have finished.
4. **T4: Loads from HBM see finished data, and Events fire.**
   - **One writer:** the caller fills the inputs of the graph, the first `inputs` arguments of `mkt.graph`, and
     no op stores to them. Any other buffer has at most one store op, outside of any loop, whose tiles cover the
     buffer exactly once. An output must have one, and so must an `mkt.alloca` that is loaded. An `mkt.tasks`
     cannot load from a buffer that it stores to.
   - **Events fire:** an `mkt.events` has one signal op, outside of any loop. Its bounds and trigger counts are the
     ones that the grid of the signalling Tasks implies. Those Tasks come before every waiting Task in program
     order, so the earliest unfinished `mkt.tasks` never waits for an unfinished one.
   - **Store before signal:** all stores of a role, including their `mkt.wait`, come before its signals.
   - **Waits cover loads:** a load from a stored buffer needs an earlier `event_wait`, in the same or an
     enclosing block, on an Event that the storing role signals. If the producer stores tiles of `s` elements and
     signals `p / q`, then a load of a tile of `t` elements at coordinate `c` that waits for `c / r` is covered
     when `r * t == q * s`. A load of a whole dimension needs an Event that counts all of its tiles.
     The same holds for the partial results of a shared Task: the merge reads the slices of all parts, so its
     Event has to count all parts.
   - **In-place updates:** a buffer that an op updates must be an input of the graph that nothing else
     touches, and the Tasks must update disjoint tiles. An output would hold garbage where it is not updated.
5. **T5: Sizes are positive.** This covers the dimensions of tiles and pages, warps and registers of a role,
   and every static bound, stride and divisor. The verifiers of the types, attributes and ops check it.
