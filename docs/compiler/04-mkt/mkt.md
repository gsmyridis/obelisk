# Dialect `mkt`

`mkt` lowers scheduled `mkf.kernel` graphs verified by `dialect-mks` into an explicit, statically verifiable abstract machine combining:

- **Inter-SM**: parametric Task families, parametric Event families (RAW data dependencies and future WAR buffer-reuse releases) with compile-time constant trigger counts, and logical HBM buffers (`mkt.gbuffer`).
- **Intra-SM**: isolated `mkt.role` blocks (`loader` / `consumer` / `storer`) with explicit warp counts and register budgets, communicating only through bounded FIFO `mkt.channel`s of linear SMEM `mkt.page`s and explicit async `mkt.token`s.

## Two-Stage Progressive Lowering

Rather than jumping directly from value-semantic `mks` into warp-specialized SMEM pipelines in a single monolithic pass, `dialect-mkt` splits lowering into progressive, independently verifiable passes over the same dialect. Both stages of `mkt` stay **target-neutral** (GPU-specific instructions like TMA, `mbarrier`, and WGMMA/`tcgen05` only appear later in `mkgen`):

### Pass 1: `lower_mks_to_mkt`

In the first stage, we lower scheduled `mkf.kernel` ops into an inter-SM task graph.
At this boundary, we perform the first stage of bufferization: every `mkg.tensor` that lives in HBM gets its own logical `mkt.gbuffer`, with no memory sharing yet.
"Logical" means it is still an abstract typed handle rather than a physical byte offset in an HBM arena:

- External graph inputs and outputs are caller-allocated HBM buffers passed in as `mkt.graph` block arguments (destination-passing style).
- Intermediate tensors passed _between_ kernels are allocated with `mkt.alloca` (one distinct `mkt.gbuffer` per intermediate).
- Virtual tensors fused _inside_ a kernel (`mkf.field`) never hit HBM and do not get a `mkt.gbuffer`.

For instance, consider a chain of four kernels: `x -> k0 -> r -> k1 -> s -> k2 -> t -> k3 -> y`.
Here `x` and `y` are passed into `mkt.graph` by the caller, while each intermediate `r`, `s`, and `t` gets its own `mkt.gbuffer` via `mkt.alloca`.

In traditional GPU frameworks (one kernel launch per op), there is an implicit whole-GPU barrier after `k1` finishes, so `k2` could safely reuse `r`'s memory to store `t`.
In a megakernel, there are no whole-GPU barriers: Tasks of `k2` can start writing `t` as soon as their tiles of `s` are ready, while other SMs running `k1` are still reading `r`.
Reusing `r` for `t` without knowing the exact Task/Event dependency graph would cause a silent Write-After-Read (WAR) data race.

Each scheduled `mkf.kernel` is lowered into a parametric grid of Tasks, `mkt.tasks` (one Task is one grid tile running on one SM, given its coordinates `(ti, tj): mkt.coord`).
Inside each Task, the stream axis (`k`) is walked sequentially with `mkt.for`.

```mlir
r    = mkt.alloca : mkt.gbuffer <[4, 4096], f16, gpu:0>
ev_r = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[1, 32]>

mkt.tasks @k0 (x, w1, r, ev_r) <grid = [1, 32]> { ... }
mkt.tasks @k1 (r, w2, y, ev_r) <grid = [1, 32]> { ... }
```

Here `B = 4` with a `128 × 128` grid tile gives `cdiv(4, 128) = 1` row tile (padded past row 4) and `cdiv(4096, 128) = 32` column tiles, so the grid and Event family both have shape `[1, 32]` (for a symbolic batch size `B`, that same dimension is written `cdiv(B, 128)`).

Because `@k0` and `@k1` run concurrently inside the same megakernel, `@k1` can't assume `r` is ready.
`@k0` signals `ev_r` with `mkt.event_signal` after storing its tile of `r`, and `@k1` waits on `ev_r` with `mkt.event_wait` before loading from `r`.
These Events lower to atomic counters in HBM/L2 -- no whole-GPU barrier needed.

Looking inside the `mkt.tasks`:

```mlir
mkt.tasks @k0 (x, w1, r, ev_r) <grid = [1, 32]> {
  ^body(ti: mkt.coord, tj: mkt.coord, x, w1, r, ev_r):
    acc0 = mkt.tile_zero : mkt.tile <[128, 128], f32>
    acc = mkt.for (acc0) <bound = 64> {
      ^loop(k: mkt.coord, a_cur: mkt.tile <[128, 128], f32>):
        ta = mkt.load_tile (x,  ti, k) <offset = [c0 * 128, c1 * 64], pad = zero>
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
```

`mkt.coord` expresses a coordinate similar to CUDA's `blockIdx.x`.
In `mkt.tasks`'s grid and inputs, `mkt.coord` tells each SM which output tile `(ti, tj)` of the grid it is running.

In `mkt.for`, `mkt.coord` is a loop variable that iterates from 0 till the upper limit.

### Pass 2: `warp_specialize_graph`

The second stage divides the body of each Task among a loader, a consumer and a storer, and connects them with channels of SMEM pages.
Transfers and matrix products become asynchronous, so all three can work at once.
[The Compiler Pipeline](../Pipeline.md) shows the result for an example.
Tasks that are one whole operation, such as attention, have no roles and stay as they are.

### Pass 3: `split_reductions`

With a small batch, a grid can have fewer Tasks than the GPU has SMs.
This pass shares the reduction of such a Task among several SMs.
One grid of Tasks becomes two:

- the **Partial Tasks**, with one more grid dimension for the part, each store a partial result and signal an Event,
- the **merging Tasks** wait until all parts of their tile are there, add them in a fixed order, and finish the Task.

This works for matrix products, for attention over a cache, and for the search for the largest element of a row.
The partial results are an ordinary buffer, and the Event is an ordinary Event.
So the verifier, which runs after every pass, also proves that no merge reads a part too early.
The number of SMs comes from the target, but the IR still names no hardware.
[mkgen](../05-mkgen/mkgen.md) explains when a split pays off.
