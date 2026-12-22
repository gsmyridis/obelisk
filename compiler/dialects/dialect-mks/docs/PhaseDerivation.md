# Demand-Driven (ALAP) Task Phase Derivation (`mks`)

This document explains **how Obelisk derives sequential execution phases inside a single GPU Task**
from a flat, loop-free `mkf.kernel` DAG and an attached `mks.schedule`.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). The full `mks` dialect
specification lives in [`Design.md`](Design.md) (§4), and the implementation lives in
[`src/analysis/phases.rs`](../src/analysis/phases.rs).

---

## 1. The Problem: Turning a Flat Math DAG into Loops

In `mkf`, a `mkf.kernel` body is a **flat, loop-free SSA DAG**. There are no `for` loops and no
explicit `prologue {}` or `epilogue {}` regions—keeping math semantics completely separate from
scheduling choices (Criterion 2).

When `mks` attaches a schedule to a kernel:

```text
mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
```

the kernel's axes are partitioned into two roles:

- **`grid` axes** split work in **space** across SMs (one Task per grid tile `(ti, tj)`).
- **`stream` axes** (`[s_0, ..., s_{m-1}]`, ordered outer-to-inner) run sequentially in **time** as
  loops inside a single Task on one SM.

Before lowering to `mkt` (where each Task needs concrete loops, SMEM page loads, and warp roles),
the compiler must recover the sequential execution structure of a Task from the flat DAG alone:

1. What runs **once before** the stream loop (**prologue**)?
2. **How many sequential passes** over a stream axis `s` are required, and **which ops and inputs**
   belong in each pass?
3. What runs **between** consecutive passes (**inter-pass**)?
4. What runs **once after** the final pass (**epilogue**)?

### Why not write explicit regions in `mkf` or use a naive rule?

- **Explicit `prologue {}` / `epilogue {}` blocks in `mkf`** would entangle schedule with math:
  fusion passes would have to guess which region to inline into, and the exact same math kernel can
  be given different schedules (for example, `stream = [d2]` vs. `stream = [d1, d2]`).
- **Naive rule 1 — *"no stream axis ⇒ epilogue"*:** wrong for loop-invariant constants and inputs
  like `eps`, `scale`, or `inv_k`, which carry no stream axis yet must run **before** the stream
  loop (prologue), and wrong for values computed **between** two passes (inter-pass).
- **Naive rule 2 — *"carries any stream axis ⇒ inside the innermost loop"*:** wrong for nested
  streams (`stream = [d1, d2]`), where `relu(acc)` carries `d1` (an outer stream axis) yet must run
  **after** the `d2` reduction loop finishes—in `d2`'s epilogue inside `d1`'s pass.
- **Naive rule 3 — *forward (ASAP) pass assignment*:** assigns inputs and pure ops to the earliest
  pass where their operands exist, causing Pass-1-only weights to be loaded during Pass 0.

---

## 2. Anatomy of a Streamed Task: Prologue, Passes, Inter-Pass, Epilogue

### What is a "pass"?

A **pass** over a stream axis `s` (with tile size $T_s$ and extent $E_s$) is **one complete
sequential sweep across the entire range of `s`**, stepping tile-by-tile:

```text
s_tile = 0, T_s, 2*T_s, ..., up to E_s
```

During a single pass, the Task streams tiles of the demanded inputs from HBM into SMEM (one `T_s`
slice at a time), computes per-tile work, and—if the pass contains a reduction over `s`—folds each
tile into a running accumulator in registers/SMEM.

**Why would a single Task ever need more than one pass over the same axis `s`?**

Because of **data dependencies across a reduction barrier**. Suppose a kernel does uncommuted
`RMSNorm → MatMul` over hidden dimension `d2 = 4096` (`T_d2 = 64`, so 64 steps per sweep):

1. First, it must compute `ss = sum_{d2}(x^2)` and `inv = rsqrt(ss / 4096 + eps)`.
2. Then, it must normalize `nx = x * inv` and compute `acc = sum_{d2}(nx * w)`.

You **cannot** compute `nx` for the very first tile `k = 0..64` until you have already seen *all*
tiles `k = 0..4096` to finish `ss` and `inv`. That reduction barrier splits the Task into **two
passes** over `d2`:

- **Pass 0** sweeps all 64 tiles of `d2` to accumulate `ss`.
- **Inter-pass `0 → 1`** runs once on the finished scalar/vector `ss` to compute `inv`.
- **Pass 1** sweeps all 64 tiles of `d2` a second time to normalize `x` with `inv` and accumulate
  `acc = nx @ w`.

> **Note — passes without reductions:** A pass does not *have* to contain a reduction. If a free
> (non-reduced) axis is placed in `stream` (for example, `grid = [d0: 128], stream = [d1: 64]` on an
> elementwise `relu`), there is still **1 pass** over `d1`: each step loads a `d1` tile, runs
> `relu`, and writes that output tile.

### Visual Timeline of One Task

#### Single-pass kernel (e.g., `MatMul → ReLU` over `d2`)

```text
Time within one Task (grid tile ti, tj) ───────────────────────────────────────────►

┌──────────────────┐   ┌──────────────────────────────────────┐   ┌────────────────┐
│     PROLOGUE     │   │             PASS 0 (axis d2)         │   │    EPILOGUE    │
│                  │──►│  for k = 0, 64, 128, ..., K:         │──►│                │
│  (empty here, or │   │    load x[ti, k], w[k, tj]           │   │  f16 = cast    │
│   loop-invariant │   │    acc += x[ti, k] @ w[k, tj]        │   │  rel = relu    │
│   constants)     │   │  (accumulates across all k tiles)    │   │  store rel     │
└──────────────────┘   └──────────────────────────────────────┘   └────────────────┘
     runs 1×                      runs ceil(K / 64)×                   runs 1×
  (before loop)                     (stream loop)                   (after loop)
```

#### Two-pass kernel (e.g., uncommuted `RMSNorm → MatMul + bias` over `d2`)

```text
Time within one Task (grid tile ti, tj) ───────────────────────────────────────────────────────────►

┌────────────┐  ┌─────────────────────────────┐  ┌───────────────┐  ┌──────────────────────────────┐  ┌────────────────┐
│  PROLOGUE  │  │        PASS 0 (d2)          │  │ INTER-PASS    │  │         PASS 1 (d2)          │  │    EPILOGUE    │
│            │─►│  for k = 0, 64, ..., K:     │─►│   (0 -> 1)    │─►│  for k = 0, 64, ..., K:      │─►│                │
│  scale =   │  │    load x[ti, k]  (ONLY x!) │  │               │  │    load x[ti, k] (reload/    │  │  cast(acc)     │
│   const    │  │    xs = x * scale           │  │  ss_f16=cast  │  │                    retain)   │  │  + bias[tj]    │
│            │  │    ss += xs * x             │  │  inv = rsqrt  │  │    load w[k, tj] (1st time!) │  │  store out     │
│            │  │                             │  │               │  │    nx  = x * inv             │  │                │
│            │  │  demanded_inputs = { x }    │  │               │  │    acc += nx @ w             │  │                │
│            │  │                             │  │               │  │  demanded_inputs = { x, w }  │  │                │
└────────────┘  └─────────────────────────────┘  └───────────────┘  └──────────────────────────────┘  └────────────────┘
   runs 1×            runs ceil(K / 64)×              runs 1×              runs ceil(K / 64)×             runs 1×
  r_depth = 0         produces r_depth = 1          r_depth = 1           produces r_depth = 2          r_depth = 2
```

Notice the shape of a `StreamPlan` for any stream axis `s` with $P$ passes:

```text
prologue  ──►  passes[0]  ──►  inter_pass[0]  ──►  passes[1]  ──►  ...  ──►  passes[P-1]  ──►  epilogue
```

There are always $P - 1$ inter-pass slots (`inter_pass[p]` sits strictly between `passes[p]` and
`passes[p + 1]`). Any phase slot may be empty (`Flat([])`).

### Summary of the Four Phase Regions (for Stream Axis `s`)

| Phase | When it runs | Carries `s`? | `r_depth` along `s` | Typical contents |
| --- | --- | --- | --- | --- |
| **Prologue** | Once, before Pass 0 | No | `0` | Loop-invariant constants (`eps`, `inv_k`), `s`-invariant pre-computations, or hoisted inner streams independent of `s` |
| **Pass `p`** (`0..P-1`) | Loop over all tiles of `s` | Yes (operands/results or reduces `s`) | Reduces `s` to `p + 1`, or yields `s` at `p` | Input tile loads (`demanded_inputs`), per-tile elementwise ops, `mkf.contract` / `mkf.reduce` |
| **Inter-pass `p → p+1`** | Once, between Pass `p` and Pass `p+1` | No | `p + 1` (`0 < d < P`), **and** feeds a later pass `q > p` | Reduction post-processing needed by the next pass (`mean`, `var`, `rsqrt`, `softmax` normalization) |
| **Epilogue** | Once, after the final pass `P - 1` | No | `P` (or `< P` if it only feeds `mkf.yield`, never a later pass) | Final casts, activations (`relu`), bias add, output scaling |

### Recursive Nesting for Multiple Stream Axes (Outer-to-Inner)

`stream = [s_0, s_1, ..., s_{m-1}]` is an **ordered list, not a set**: **"outer-to-inner"** is
literally the **nesting order of the `for` loops** inside one Task:

- `s_0` is the **outermost** loop (steps slowest).
- Each subsequent axis is nested **inside** the previous one, down to `s_{m-1}`, the **innermost**
  loop (steps fastest).

Flipping the order changes both **data reuse** and **register/SMEM lifetime**. Compare the two
orderings on `MatMul → ReLU` with `grid = [d0: 128]`:

```text
stream = [d1: 128, d2: 64]                   stream = [d2: 64, d1: 128]
(d1 outer, d2 inner)                         (d2 outer, d1 inner)
───────────────────────────────────────      ───────────────────────────────────────
for n in d1 (step 128):      // OUTER        for k in d2 (step 64):       // OUTER
  acc = 0                    // 1 tile         load a[m, k]               // reused across n
  for k in d2 (step 64):     // INNER          for n in d1 (step 128):    // INNER
    acc += a[m, k] @ b[k, n]                     acc[n] += a[m, k] @ b[k, n]
  out[m, n] = relu(cast(acc))                  // (all n accumulators must stay live!)
  // tile finished; registers freed          for n in d1 (step 128):
                                               out[m, n] = relu(cast(acc[n]))
```

To represent this nesting cleanly, each phase slot (`prologue`, `passes[p].body`, `inter_pass[p]`,
`epilogue`) in a `StreamPlan` is itself a `PhaseBody`, which can be either:

- `PhaseBody::Flat(ops)` — no more active stream axes; run `ops` once in topological order.
- `PhaseBody::Stream(StreamPlan)` — another nested stream plan over the next inner axis.

`derive_level` peels off the outermost axis `s` first (`remaining_stream.split_first()`) to build
the outer `StreamPlan`, then recurses with the remaining inner axes to fill each of its slots:

```text
StreamPlan(axis = d1)
├── prologue:   Flat([])   (or StreamPlan(axis = d2) if something reduces d2 without d1!)
├── passes[0]:
│     └── body: StreamPlan(axis = d2)
│           ├── prologue:  Flat([])
│           ├── passes[0]: Flat([acc = contract(a, b) reduce {d2}])
│           └── epilogue:  Flat([f16 = cast(acc), rel = relu(f16)])
├── inter_pass: []
└── epilogue:   Flat([])
```

Here, `cast` and `relu` run once per `d1` tile, right after that tile's `d2` reduction loop
finishes—which is `d2`'s epilogue nested inside `d1`'s Pass 0.

---

## 3. What Is ALAP, and Why "Demand-Driven"?

In compiler and hardware scheduling, there are two classic ways to assign operations to time slots
(here, stream passes `0, 1, ...`):

- **ASAP (As Soon As Possible) — forward / data-ready driven:**
  Walk **forward** from kernel inputs and schedule each op/input in the **earliest** pass where its
  operands are ready.
- **ALAP (As Late As Possible) — backward / demand-driven:**
  Start from the **sinks** that actually require a pass to exist (reductions eliminating `s` or
  demanded outputs carrying `s`) and walk **backward** along SSA def-use edges, scheduling each
  `s`-carrying op or input **only in the pass(es) that demand it**.

### Why ASAP Fails on Multi-Pass Kernels

Consider the 2-pass `RMSNorm → MatMul` kernel above. Both `x` (`in 0`) and `w` (`in 1`) are kernel
block arguments—both are "ready" before Pass 0 begins (`r_depth = 0`).

```text
ASAP (forward from inputs):                     ALAP (backward from pass sinks):
───────────────────────────                     ────────────────────────────────
  x (ready at t=0) ──┐                            Pass 0 sink: ss = contract(xs, x)
  w (ready at t=0) ──┼─► assigned to Pass 0!        ◄── demands xs ◄── demands x, scale
                     │   (WRONG: Pass 0 never       (w is NEVER visited in Pass 0)
                     │    uses w! Loads w early,
                     │    wastes SMEM, and marks  Pass 1 sink: acc = contract(nx, w)
                     │    w as a 2-pass input!)     ◄── demands nx, w ◄── demands x, inv
```

With **demand-driven (ALAP)** assignment:

1. **No wasted loads:** `w` is only demanded by Pass 1's `acc = contract(nx, w)`, so
   `passes[0].demanded_inputs = {0}` (`x` only) and `passes[1].demanded_inputs = {0, 1}` (`x`, `w`).
2. **Accurate multi-pass reuse tracking:** `input_pass_counts` reports `[2, 1, 0]` (`x` is demanded
   in 2 passes, `w` in 1 pass, grid-only `bias` in 0 passes). The `mks` verifier uses these counts to
   enforce that `reuse = { in p: reload | retain }` is specified only on genuinely multi-pass inputs
   (`pass_count >= 2`).
3. **Epilogue stays as late as possible:** A non-stream op at `r_depth = 1` that does *not* feed
   Pass 1 (e.g., an auxiliary output computed from `ss` and yielded directly) is **not** forced into
   `inter_pass[0]`—it waits until `epilogue`.
4. **Recomputation over full-axis materialization:** If an `s`-carrying pure elementwise op *is*
   demanded by both Pass 0 and Pass 1, backward propagation places it in both passes so it is
   recomputed on the fly per tile rather than buffering an entire `[..., E_s]` intermediate in SMEM.
5. **Automatic dead-code elimination:** Ops unreachable from `mkf.yield` are never demanded and never
   appear in any phase.

---

## 4. The Algorithm (`derive_phases` / `derive_level`)

[`derive_phases`](../src/analysis/phases.rs) wraps [`derive_level`](../src/analysis/phases.rs),
which processes one stream axis `s` at a time from `remaining_stream = [s, inner...]`.

### Core Data Structures

```text
KernelPhases
├── root: PhaseBody
│     ├── Flat(Vec<Operation>)
│     └── Stream(StreamPlan)
│           ├── axis:       AxisId
│           ├── prologue:   PhaseBody
│           ├── passes:     Vec<StreamPass { demanded_inputs: BTreeSet<usize>, body: PhaseBody }>
│           ├── inter_pass: Vec<PhaseBody>        // len == passes.len() - 1
│           └── epilogue:   PhaseBody
└── input_pass_counts: Vec<usize>                 // max passes demanding each kernel input
```

### Key Concepts: Pass Seeds & `input_pass_counts`

Before stepping through the algorithm, two terms appear throughout the walkthroughs below:

#### What is a "pass seed"?

Because ALAP walks **backward** from sinks to inputs, it needs **starting points ("seeds")**—the
specific ops or yielded values that *require* a sweep (pass) over stream axis `s` to exist in the
first place. Once each seed is placed in its pass `p`, backward propagation pulls in every
`s`-carrying op and input that feeds it.

There are **two kinds of seeds** along stream axis `s`:

1. **Reduction seeds:** any op (`mkf.contract`, `mkf.reduce`) that **eliminates `s`**. Computing
   its accumulator requires sweeping all tiles of `s`, so it seeds **Pass `p = r_depth(op) - 1`**
   (`r_depth = 1` → Pass 0, `r_depth = 2` → Pass 1, etc.).
2. **Output seeds:** any value in `demanded_outputs` (`mkf.yield` at the top level) whose axes
   **still carry `s`**. Even with *zero* reductions (e.g., row-streamed `relu` with
   `stream = [d1: 64]` in Example 3), producing a streamed output still requires sweeping `s`
   tile-by-tile, so it seeds **Pass `p = r_depth(val)`**.

If a level has neither reduction seeds nor output seeds, nothing at that level touches `s` and `s`
is skipped.

#### What is `input_pass_counts`?

`input_pass_counts` is a vector with **one integer per `mkf.kernel` input operand** (in argument
order `in 0, in 1, ...`). Entry `input_pass_counts[i]` is the maximum number of distinct passes
within any single `StreamPlan` that demand input `i`:

| Value | Meaning for kernel input `in i` | Example |
| --- | --- | --- |
| **`0`** | **Not streamed** (carries no stream axis; loaded once per Task outside the stream loop) | Grid-only `bias: {d1}` in Example 2 (`[2, 1, 0]`) |
| **`1`** | Streamed in **one pass** only (no cross-pass reuse needed) | `a` and `b` in Hero 1 (`[1, 1]`); `w` in Pass 1 of Example 2 |
| **`≥ 2`** | Demanded in **multiple passes over the same stream axis** | `x` in Example 2 (`[2, 1, 0]` — needed in both Pass 0 and Pass 1 over `d2`) |

`dialect-mks` uses `input_pass_counts` to verify `reuse = { in p: reload | retain }` (requiring
`input_pass_counts[p] >= 2`, so you cannot attach a multi-pass reuse policy to a single-pass or
grid-only input). For nested streams (`stream = [d1, d2]`), counts take the **max** across levels
rather than summing them—so 1 pass over `d1` containing 1 pass over `d2` reports `1`, not `2`.

### The Six Steps of `derive_level`

Given `active_ops`, `demanded_outputs` (`mkf.yield` operands at the top level), and
`remaining_stream`:

1. **Backward liveness (`compute_live_ops`):**
   Walk backward from `demanded_outputs` within `active_ops` to compute `live_ops` (preserving
   topological order).
   - Base case: if `remaining_stream` is empty, return `PhaseBody::Flat(live_ops)`.
   - Otherwise pop `s` as the current stream axis, leaving `inner`, and define
     `level_axes = {s} ∪ inner`.

2. **Forward reduction depth (`r_depth`) along `s`:**
   Walk `live_ops` in topological order:
   - Kernel arguments (and values defined outside `live_ops`) have `r_depth = 0`.
   - If `op` implements `ReduceOpInterface` and reduces `s`:
     `r_depth(op) = max(r_depth(operands)) + 1`.
   - Otherwise:
     `r_depth(op) = max(r_depth(operands))`.

3. **Collect pass seeds for `s`:**
   - Every op `op` that reduces `s` seeds **Pass `p = r_depth(op) - 1`**.
   - Every `val` in `demanded_outputs` whose field axes contain `s` seeds **Pass
     `p = r_depth(val)`** (this ensures streamed free outputs with zero reductions still get a pass).
   - If no seeds exist (`max_pass == None`), nothing at this level carries or reduces `s` → skip `s`
     and recurse directly on `inner`. Otherwise `num_passes = max_pass + 1`.

4. **Backward ALAP demand propagation per pass `p in 0..num_passes`:**
   Initialize a `worklist` with the operands of Pass `p`'s seed ops (plus seed output values). While
   popping `val` from `worklist`:
   - **Boundary stop condition:** if `value_axes(val) ∩ level_axes == ∅`, **stop**. The value
     carries neither `s` nor any inner stream axis, so it lives outside the `s` loop (prologue,
     inter-pass, or grid-only input).
   - If `val` is kernel block argument `in_idx`, insert `in_idx` into `pass_inputs[p]`.
   - If `val` is defined by an op `def_op` in `live_ops` that does *not* reduce `s`, insert `def_op`
     into `pass_op_sets[p]` and push `def_op`'s operands onto `worklist`. (If `def_op` reduces `s`,
     stop—it already owns an earlier pass.)

5. **Partition non-pass ops into prologue, inter-pass, and epilogue:**
   Let `non_pass_set` be every op in `live_ops` not in any `pass_op_sets[p]`. Run
   `compute_feeds_later_pass` (backward walk from `pass_op_sets[1..]` through `non_pass_set` ops
   with `r_depth > 0`). Then for each `op` in `non_pass_set` with `d = r_depth[op]`:
   - `d == 0` → **`prologue_ops`**
   - `0 < d < num_passes` **and** `op ∈ feeds_later_pass` → **`inter_pass_ops[d - 1]`**
   - otherwise → **`epilogue_ops`**

6. **Recurse inward on `inner` stream axes & aggregate `input_pass_counts`:**
   Compute the escaping values (`subgroup_outputs`) for `prologue_ops`, each `inter_pass_ops[p]`,
   and `epilogue_ops` (and use `pass_seed_outputs[p]` for each pass), then recursively call
   `derive_level(..., inner)` on each group to populate the `StreamPlan`.
   Finally, `collect_input_pass_counts` walks the finished tree and sets `input_pass_counts[i]` to
   the maximum number of passes within any single `StreamPlan` that demand input `i`.

---

## 5. Concrete IR Walkthroughs

### Example 1: Single-Pass `MatMul → ReLU` (Hero 1)

```text
r = mkf.kernel (x, w1) [
  in_accesses:  mkf.accesses [[d0, d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule:     mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
] {
  ^body(a: mkf.field <{d0, d2}, f16>,     // in 0, r_depth = 0
        b: mkf.field <{d1, d2}, f16>):    // in 1, r_depth = 0
    acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>  // reduces d2 -> r_depth = 1
    f16 = mkf.cast (acc)                  : mkf.field <{d0, d1}, f16>  // r_depth = 1
    rel = mkf.relu (f16)                  : mkf.field <{d0, d1}, f16>  // r_depth = 1
    mkf.yield (rel)
}
```

- **Seeds (`s = d2`):** `acc` reduces `d2` (`r_depth = 1`) → seeds Pass 0. Yielded `rel` has axes
  `{d0, d1}` (no `d2`) → no output seed.
- **Backward from Pass 0:** `acc` pulls `a` (`in 0`) and `b` (`in 1`); both carry `d2`.
- **Non-pass ops:** `f16` and `rel` have `r_depth = 1 == num_passes` → `epilogue`.

Derived `KernelPhases`:

```text
StreamPlan(axis = d2)
  prologue:   Flat([])
  passes[0]:  demanded_inputs = {0, 1}
              body = Flat([acc])
  inter_pass: []
  epilogue:   Flat([f16, rel])
input_pass_counts = [1, 1]
```

---

### Example 2: 2-Pass Uncommuted `RMSNorm → MatMul + bias` (Full ALAP Showcase)

This exercises every phase slot—prologue, Pass 0, inter-pass, Pass 1, and epilogue—and shows how
ALAP delays `w` (`in 1`) until Pass 1 while keeping grid-only `bias` (`in 2`) out of all passes:

```text
y = mkf.kernel (x, w, bias) [
  in_accesses:  mkf.accesses [[d0, d2], [d2, d1], [d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule:     mks.schedule <
    grid   = [d0: 128, d1: 128],
    stream = [d2: 64],
    reuse  = { in 0: reload }
  >
] {
  ^body(x:    mkf.field <{d0, d2}, f16>,    // in 0, r_depth = 0
        w:    mkf.field <{d1, d2}, f16>,    // in 1, r_depth = 0
        bias: mkf.field <{d1}, f16>):       // in 2, r_depth = 0 (no d2)

    scale  = mkf.const 0.000244             : mkf.field <{}, f16>       // r_depth = 0, no d2
    xs     = mkf.mul (x, scale)             : mkf.field <{d0, d2}, f16> // r_depth = 0, has d2
    ss     = mkf.contract (xs, x) reduce {d2} : mkf.field <{d0}, f32>   // reduces d2 -> r_depth = 1
    ss_f16 = mkf.cast (ss)                  : mkf.field <{d0}, f16>     // r_depth = 1, no d2
    inv    = mkf.rsqrt (ss_f16)             : mkf.field <{d0}, f16>     // r_depth = 1, no d2
    nx     = mkf.mul (x, inv)               : mkf.field <{d0, d2}, f16> // r_depth = 1, has d2
    acc    = mkf.contract (nx, w) reduce {d2} : mkf.field <{d0, d1}, f32> // reduces d2 -> r_depth = 2
    acc16  = mkf.cast (acc)                 : mkf.field <{d0, d1}, f16> // r_depth = 2, no d2
    out    = mkf.add (acc16, bias)          : mkf.field <{d0, d1}, f16> // r_depth = 2, no d2
    mkf.yield (out)
}
```

Step-by-step trace along `s = d2`:

- **Seeds:** `ss` (`r_depth = 1`) → **Pass 0**; `acc` (`r_depth = 2`) → **Pass 1** (`num_passes = 2`).
- **Pass 0 backward from `ss`:**
  - Pulls `xs` (`{d0, d2}`) and `x` (`in 0`).
  - From `xs`, visits `scale` (`{}`): disjoint from `{d2}` → **stops**.
  - `w` (`in 1`) is **never visited**.
- **Pass 1 backward from `acc`:**
  - Pulls `nx` (`{d0, d2}`) and `w` (`in 1`).
  - From `nx`, pulls `x` (`in 0`) and visits `inv` (`{d0}`): disjoint from `{d2}` → **stops**.
- **Non-pass classification:**
  - `scale`: `r_depth = 0` → **`prologue`**.
  - `ss_f16`, `inv`: `r_depth = 1 < 2` and transitively feed `nx` in Pass 1 → **`inter_pass[0]`**.
  - `acc16`, `out`: `r_depth = 2` → **`epilogue`**. (`bias` lacks `d2`, so it is never streamed.)

Derived `KernelPhases`:

```text
StreamPlan(axis = d2)
  prologue:      Flat([scale])
  passes[0]:     demanded_inputs = {0}       // ONLY x
                 body = Flat([xs, ss])
  inter_pass[0]: Flat([ss_f16, inv])
  passes[1]:     demanded_inputs = {0, 1}    // x and w (NOT bias)
                 body = Flat([nx, acc])
  epilogue:      Flat([acc16, out])
input_pass_counts = [2, 1, 0]
```

---

### Example 3: Streamed Free Axis with Zero Reductions

```text
y = mkf.kernel (x) [
  in_accesses:  mkf.accesses [[d0, d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule:     mks.schedule <grid = [d0: 128], stream = [d1: 64]>
] {
  ^body(x: mkf.field <{d0, d1}, f16>):
    rel = mkf.relu (x) : mkf.field <{d0, d1}, f16>  // r_depth = 0, carries d1
    mkf.yield (rel)
}
```

- There are **zero** reductions over `d1`, so `reduction_seeds` is empty.
- Because `rel` is in `demanded_outputs` and carries `d1`, it seeds **Pass `r_depth(rel) = 0`**.
- Backward propagation pulls `rel` and `x` (`in 0`) into Pass 0.

Derived `KernelPhases`:

```text
StreamPlan(axis = d1)
  prologue:   Flat([])
  passes[0]:  demanded_inputs = {0}
              body = Flat([rel])
  inter_pass: []
  epilogue:   Flat([])
input_pass_counts = [1]
```

---

### Example 4: Nested Streams (`stream = [d1, d2]`) and Automatic Hoisting

#### 4a. Nested `MatMul → ReLU`
Take the exact same IR as Example 1, but change the schedule so one Task walks output columns `d1`
sequentially (keeping the `a` row hot on-chip):

```text
schedule: mks.schedule <grid = [d0: 128], stream = [d1: 128, d2: 64]>
```

- **Outer level (`s = d1`, `level_axes = {d1, d2}`):**
  - Nothing reduces `d1` (`r_depth = 0`). Yielded `rel` carries `d1` → seeds `d1` Pass 0.
  - Backward from `rel` pulls `f16`, `acc`, and inputs `a` (`{d0, d2}` intersects `level_axes`) and
    `b` (`{d1, d2}`).
- **Inner level (`s = d2` inside `d1.passes[0]`):**
  - `acc` reduces `d2` (`r_depth = 1`) → `d2` Pass 0.
  - `f16` and `rel` lack `d2` (`r_depth = 1`) → **`d2`'s epilogue** (running once per `d1` step!).

```text
StreamPlan(axis = d1)
  prologue: Flat([])
  passes[0]: demanded_inputs = {0, 1}
    StreamPlan(axis = d2)
      prologue:  Flat([])
      passes[0]: demanded_inputs = {0, 1}, body = Flat([acc])
      epilogue:  Flat([f16, rel])
  epilogue: Flat([])
input_pass_counts = [1, 1]   // max across levels, NOT double-counted as 2!
```

#### 4b. Automatic Hoisting of an Outer-Invariant Inner Reduction
Now add an inner `d2`-reduction `ss` that does **not** depend on `d1`, under the same nested
schedule `grid = [d0: 128], stream = [d1: 128, d2: 64]`:

```text
^body(a: mkf.field <{d0, d2}, f16>,
      b: mkf.field <{d1, d2}, f16>):
  ss  = mkf.contract (a, a) reduce {d2} : mkf.field <{d0}, f32>     // no d1!
  acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32> // has d1
  out = mkf.mul (acc, ss)               : mkf.field <{d0, d1}, f32>
  mkf.yield (out)
```

At the outer level (`s = d1`, `level_axes = {d1, d2}`):
- `out` seeds `d1` Pass 0 and traces backward to `acc` (`{d0, d1}`) and `ss` (`{d0}`).
- `ss`'s result has axes `{d0}`—**disjoint from `{d1, d2}`**—so Pass 0 stops at `ss`!
- That leaves `ss` in `non_pass_set` with `r_depth(along d1) == 0` → **`d1.prologue`**.
- Recursing on `d1.prologue` with `inner = [d2]` turns it into a `StreamPlan(d2)` that runs **once
  before the `d1` loop** rather than recomputing `ss` on every `d1` tile:

```text
StreamPlan(axis = d1)
  prologue: StreamPlan(axis = d2)                      // hoisted out of d1 loop!
    passes[0]: demanded_inputs = {0}, body = Flat([ss])
  passes[0]: demanded_inputs = {0, 1}
    StreamPlan(axis = d2)
      passes[0]: demanded_inputs = {0, 1}, body = Flat([acc])
      epilogue:  Flat([out])
```

This gives loop-invariant code motion (LICM) across nested stream axes for free, straight out of
the `level_axes` stop condition.
