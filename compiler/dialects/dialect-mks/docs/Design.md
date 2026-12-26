# `mks` Dialect Design

`mks` (`mksched`) says when and where each kernel of a graph runs. It attaches a declarative
`mks.schedule` attribute to [`mkf.kernel`](../../dialect-mkf/docs/Design.md), checks that the
schedule is legal, and derives what the next level needs from it: the phases of a Task and the
Events between Tasks. It has no ops or types of its own.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). "Criterion N" refers to the numbered
design criteria in [`CLAUDE.md`](../../../../CLAUDE.md). The crate documentation in
[`src/lib.rs`](../src/lib.rs) maps the source files. Three companion documents go deeper:

| Document | Question |
| --- | --- |
| [`TileSelection.md`](TileSelection.md) | Which tile sizes and wait granularity should a schedule have? |
| [`PhaseDerivation.md`](PhaseDerivation.md) | What does a Task run before, inside and after its loops? |
| [`EventPlanning.md`](EventPlanning.md) | Which Events order the Tasks, and how often are they signalled? |

---

## 1. Pipeline Position & Crate Boundary

A `TargetSpec` or an autotuner chooses the numbers in a schedule. The attribute itself and every
analysis on it are target-neutral: the same code serves every GPU.

1. **`mkg` and `mkf`** hold the math and fuse it into kernels. They know nothing about schedules or
   GPUs.
2. **`mks`** attaches `schedule: mks.schedule <...>` to every kernel, verifies the schedules, and
   derives phases and Events.
3. **`mkt`** turns each scheduled kernel into an `mkt.tasks`, each gated edge into an `mkt.events`,
   and each tensor between kernels into a logical HBM buffer.
4. **`mkgen`** emits Mojo with instructions of one GPU architecture.

**Why an attribute on `mkf.kernel`, and not a second set of ops?** The separate crate enforces
Criterion 2: a fusion pass in `dialect-mkf` cannot depend on a tile size, because the type does not
exist there. An attribute avoids a copy of every `mkf` op and type, and a scheduled program is still
textual IR that can be printed, parsed and verified.

**Why choose tile sizes before `mkt`, and not in `mkgen`?** The footprint of a Task determines which
Events exist and how often they are signalled, and every SMEM page in `mkt` has a static shape. Both
need the tile sizes. In return, footprints, trigger counts and the proofs of race and deadlock
freedom are written once for all targets.

---

## 2. Declarative Schedule & Axis Partition

```text
mks.schedule <
  grid    = [d0: 128, d1: 128],
  cluster = [d0: 2, d1: 1],          // optional, 1 SM per grid axis by default
  stream  = [d2: 64],
  wait    = { in 0: stream_step },   // optional, `task` by default
  reuse   = { in 0: reload }         // optional, for operands that several passes read
>
```

- **Operands by index.** `in 0` is the first kernel input. An attribute cannot refer to an SSA value.
- **`cluster`** lets several SMs share one Task. Each of its axes is a grid axis, and the count divides
  the grid tile, so that every SM gets an equal static part. The Task stays one Task for footprints and
  trigger counts. `mks` represents and verifies clusters, but the lowering to `mkt` rejects them for now.
- **Only the iteration space.** Warp counts, register budgets, pipeline depth and the assignment of
  Tasks to SMs belong to `mkt` and `mkgen`.
- **Padded axes are legal.** A size, static or symbolic, need not be a multiple of the tile size. The
  part of a tile past the end of a tensor is filled when it is loaded and dropped when it is stored.

### Which axes go where

```text
reduced ⊆ stream            every reduction axis is walked inside one Task (S2)
grid    ⊆ common_outputs    every grid axis appears in every output       (S3)
grid ⊔ stream = all_axes    every axis is in exactly one of the two       (S1)
```

`stream` may hold more than the reduction axes. A free axis belongs there in two cases:

1. **It is missing from some output.** Say a kernel yields `out0 {d0, d1}` and `out1 {d0}`. With `d1` in
   `grid`, all Tasks `(ti, *)` would write the same elements of `out1`. So `d1` must be a stream axis:
   `grid = [d0: 128], stream = [d1: 64]`.
2. **One Task should cover more.** An elementwise kernel on `[B, 4096]` with
   `grid = [d0: 128], stream = [d1: 64]` walks a whole row per Task instead of spreading it over many
   small ones. A matrix product with `grid = [d0: 128], stream = [d1: 128, d2: 64]` keeps its row of the
   left operand close while it goes through the output columns.

`mks` accepts and verifies all of these. The lowering to `mkt` currently takes one stream axis with one
pass, and rejects the rest with an error.

### Planned: splitting a reduction (Split-K)

With a small batch there may be fewer grid tiles than SMs. The usual answer is to split the reduction
between Tasks, but a reduction axis never goes into `grid`. A planned rewrite, in the style of `rfactor`
in Halide and TVM, will instead split the kernel in two: a partial kernel with a new free axis `s`, which
can go into `grid` and writes `[S, ...]` in the accumulation dtype, and a merge kernel that reduces `s` in
its stream and hosts the epilogue. The order of additions stays deterministic and `mkt` needs no
special case.

### Structured ops

A lookup by a runtime index, decode attention with its KV-cache update, and argmax have no
projected-permutation access maps, so no `mkf.kernel` can express them. They pass through `mkf` as
they are and become one `mkt.tasks` each. `StructuredOpInterface` (in `mkg`) tells `mks` what it needs:

| Method             | Says                                                                                          |
| ------------------ | --------------------------------------------------------------------------------------------- |
| `grid_tiles`        | For each result dimension: `Any` number of elements per Task, a `Fixed` number of elements per Task, or `Whole` |
| `operand_reads`    | For each operand dimension: the Task's own tile along a grid axis, or `Whole`                 |
| `updated_operands` | Operands whose buffer the op also writes                                                      |

- **Schedule:** the grid follows from `grid_tiles`. `stream` is empty and every wait is per Task.
  `ScheduleConfig::tile_row` sets the rows per Task, 1 by default, so that a batch spreads over as many
  SMs as it can. A symbolic batch uses `tile_m`, because the next kernel waits for `tile_m` rows at
  once, and with smaller Tasks the trigger count would depend on the symbol (§5).
- **Events:** the accesses go through the same alignment table as those of kernels.
- **In-place updates:** attention appends to its KV caches. Values stay immutable for everyone else,
  because an updated operand must be a graph input with exactly one use. `mkg` checks this, and `mkt`
  checks the buffers again (T4).

---

## 3. Concrete Scheduled IR Examples

### 3.1 Two-Layer MLP: `MatMul → ReLU → MatMul`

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

`mkf` has no `prologue {}` or `epilogue {}` regions. What runs when is derived from the body of the
kernel and the stream axes of its schedule, so it can never disagree with the math. For one stream axis
`s`:

- The **reduction depth** of a value is the number of reductions over `s` on the way to it.
- A reduction at depth `d` runs in **pass** `d - 1`. An op or input with `s` runs in the passes whose
  results need it, found by walking backward. An input that only pass 1 uses is not loaded in pass 0.
- An op without `s` runs in the **prologue** if its depth is 0, **between two passes** if a later pass
  needs it, and otherwise in the **epilogue**.
- Every phase may contain passes over the remaining, inner stream axes.

If several passes need an operand, `reuse` says whether each loads it again (`reload`) or whether it
stays in SMEM (`retain`).

[`PhaseDerivation.md`](PhaseDerivation.md) has the algorithm, the simpler rules that fail, and worked
examples.

---

## 5. Footprints, Cross-SM Events, & Static Trigger Counts

An access map binds each tensor dimension to at most one axis, so the footprint of a Task is an
axis-aligned box: one interval per tensor dimension. For an axis with extent $E$ and tile size $T$ it is

- on a **grid axis** at coordinate $g$: $[g T, \min((g + 1) T, E))$,
- on a **stream axis**, under `wait = task`: $[0, E)$, since one wait covers all steps,
- on a **stream axis**, under `wait = stream_step`: $[k T, \min((k + 1) T, E))$ at step $k$,
- on a **pinned zero**: $[0, 1)$.

Boxes overlap if their intervals overlap in every dimension, so Events can be planned one dimension at a
time. The rule is that **each producer Task signals one Event, each wait polls one Event, and the
trigger count is a constant**, for every value of the symbolic sizes. Per dimension, with producer tile
$T_p$ and consumer tile $T_c$:

| Producer | Consumer | Extent | Elements per Event | Trigger count |
| --- | --- | --- | --- | --- |
| Whole dimension | Any | Any | Whole dimension | 1 |
| $T_p$ | $T_c$ that divides $T_p$ | Any | $T_p$ | 1 |
| $T_p$ | Whole dimension | Static $N$ | Whole dimension | $\lceil N / T_p \rceil$ |
| $T_p$ | Any other $T_c$ | Static $N$ | $G = \text{lcm}(T_p, T_c)$, at most the whole dimension | $G / T_p$, fewer in a partial last span |
| $T_p$ | Whole dimension, or any other $T_c$ | Symbolic | Rejected | Would depend on the symbol |

The trigger count of an Event is the product over the dimensions.
[`EventPlanning.md`](EventPlanning.md) derives the table and discusses what the rule costs.

Example: `MatMul1` has tiles of 128 along the dimension that `MatMul2` streams over in steps of 64. Under
`wait = stream_step`, `MatMul2` waits for one Event with trigger count 1 every two steps, and reads the tile
while it is likely still in L2.

---

## 6. Memory & Two-Stage Bufferization (`mks → mkt` Handoff)

`mkg`, `mkf` and `mks` have values, not buffers. Buffers appear in two stages:

1. **On entry to `mkt`:** every tensor between two kernels gets its own logical HBM buffer. No memory is
   shared.
2. **Inside `mkt` (planned):** buffers whose lifetimes do not overlap share memory.

The second stage has to know the Events. There are no barriers in a megakernel: Tasks of kernel K3 may
start while Tasks of K2 still read the buffer of K1. Sharing memory by the order of ops in the graph alone
would let K3 overwrite that buffer too early, which is a write-after-read race. So the planned pass works
on the order that Events imply, adds release Events that the readers signal and the next writer waits
for, and checks that data dependencies, releases and the Task order of each SM have no cycle together.

---

## 7. Verifier Specification (`verify_scheduled_graph`)

The verifier looks at each op and each edge once and needs no solver. It runs after every kernel and
structured op has a schedule. [`src/verify.rs`](../src/verify.rs) implements it.

| Rule | Requirement |
| --- | --- |
| **S1** Exact partition | Every axis is in `grid` or in `stream`, once, and no other axis is named. |
| **S2** Reductions stream | Every axis that an `mkf.contract` or `mkf.reduce` eliminates is in `stream`. |
| **S3** Disjoint writes | Every grid axis appears in every output. |
| **S4** Sizes | Static extents, tile sizes and cluster counts are positive. A cluster axis is a grid axis, and its count divides the tile. |
| **S5** Operand clauses | Every `in <idx>` exists. `wait = stream_step` needs a gated operand and a stream axis over a dimension that the producer splits between Tasks. `reuse` needs an operand that at least two passes read, and `retain` needs static extents along the stream axes for which the operand is kept. |

A **structured op** must have no `stream` axes and one grid axis per result dimension, with the tile size
that `grid_tiles` asks for. The verifier does not look at its `wait` and `reuse` clauses, which have no
effect.

After these rules, every gated edge must match a row of the table in §5 that is not rejected. The verifier
returns the resulting `EventPlan`.

---

## 8. Prior Art & Rejected Alternatives

A schedule as an attribute next to the op follows IREE's `#iree_codegen.lowering_config`.

| Alternative | Why not | Criterion |
| --- | --- | --- |
| Loop transformations as in TVM TensorIR or MLIR Transform | They mix math with schedule and change loops in place. | 2, 5, 8 |
| Tile shapes inside the graph, as in Mirage's `threadblock::Graph` | `grid_dim` and `forloop_range` become part of the tensor shapes. | 2 |
| Symbolic analysis across loops, as in Helion | General subscripts need a symbolic solver, with a barrier as the fallback. | 5 |
| Concrete task lists, as in mk-v2 and MPK | They need concrete shapes at compile time, so a symbolic `B` cannot be verified. | 5 |
| A second, scheduled copy of all `mkf` ops | It doubles parsers and verifiers and needs a pass that only copies. | 2 |
