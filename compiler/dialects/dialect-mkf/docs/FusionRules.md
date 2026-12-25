# Fusion rules (`mkf`)

Fusion puts two ops into one kernel so the value between them is never written to HBM. This file
states which fusions `mkf` performs and under what conditions. Terms are defined in
[`CONTEXT.md`](../../../../CONTEXT.md); the full schedule-free IR spec lives in
[`Design.md`](Design.md); downstream scheduling lives in
[`dialect-mks/docs/Design.md`](../../dialect-mks/docs/Design.md).

Status: `mkg → mkf` lowering (`LowerMkgToMkf`), folding of producer-side broadcasts, and `SF1–SF3`
(`FuseKernels`) are implemented. Each rule says what its first version leaves out.

## Where fusion runs

View canonicalization and structural fusion are the second and third stages of the middle pipeline,
before scheduling enters in `dialect-mks`:

1. **Lower (`mkg → mkf`)** _(target-independent)_: each `mkg` op becomes its own `mkf.kernel`.
2. **Fold views (`FoldViews`)** _(target-independent canonicalization)_: 0-op view kernels
   (`transpose`, `broadcast`, size-1 `reshape`) fold unconditionally into neighbor access maps via
   `inline_producer`, even when multi-use on the producer side.
3. **Fuse (`FuseKernels`: `SF1–SF3`)** _(target-independent legality; pluggable policy)_: compute
   kernels are merged by the structural fusion rules below.
4. **Schedule (`dialect-mks`)** _(target-informed via `TargetSpec` / autotuner)_: each kernel gets
   `schedule: mks.schedule <...>` (grid axes, stream axes, tile sizes, wait granularity).

View folding and fusion run before scheduling because a fused kernel gets one schedule, and
`dialect-mkf` stays 100% schedule-free and target-free. They run after lowering because the fused
result needs an op that can hold several ops, and `mkf.kernel` is that op.

## Principles

- **Structure, not identity.** Rules inspect op interfaces (`ElementwiseOpInterface`,
  `ReduceOpInterface`), never op names (`relu`, `add`). Adding a new elementwise op needs no new
  rule.
- **No named composite patterns.** There is no rule of the form "MatMul followed by Add becomes
  MatMulAdd". Algebraic rewrites that change the math (such as hoisting reduction-invariant scales
  like RMSNorm's `inv_rms` past linear ops) belong explicitly in `mkg` (see
  [`dialect-mkg/docs/AlgebraicRewrites.md`](../../dialect-mkg/docs/AlgebraicRewrites.md)).
- **Legality separate from policy.** One pure function `can_fuse(P, C, edge)` decides whether a
  fusion is structurally valid. A separate policy decides whether to take it.
- **Predictable.** Rules are deterministic and applied in a fixed order. Adding or removing one op
  in a fusable chain must not cause a performance cliff.
- **Fixed point.** Rules are applied in rounds until a round fuses nothing, because folding one
  link of a chain can expose the next.

## Single mechanical rewrite (`inline_producer`)

All fusion rules share one rewrite:

1. Align the producer `P`'s `out_accesses` for the shared edge with the consumer `C`'s
   `in_accesses` for that operand, producing a positional axis remap `remap: [Option<AxisId>; 32]`
   (bounded by `AxisId::MAX = 32`). Unmatched axes of `P` or `C` are appended as fresh positional
   `AxisId`s.
2. Inline `P`'s body ops into `C` with all `mkf.field` types and `reduce_axes` attributes remapped
   through `remap`.
3. Replace `C`'s block argument for the shared edge with `P`'s yielded `mkf.field`, drop the shared
   operand/access (or retain `P`'s output as an extra yield if `P` has other users and policy
   allows multi-output fusion), and deduplicate identical `(operand, access)` pairs.

## Canonicalization: 0-Op View Folding (`FoldViews`)

Before policy-driven compute fusion (`SF1–SF3`), a dedicated canonicalization pass (`FoldViews`)
eliminates 0-op view kernels (`transpose`, `broadcast`, size-1 `reshape` — kernels whose body is
solely `mkf.yield`) using the same `inline_producer` rewrite:

- **Producer views (`view → anything`):** fold **unconditionally into every consumer**, even when
  the view has **multiple users**, then DCE the dead view. Inlining a 0-op view duplicates zero
  compute and prevents materializing a transposed or broadcasted copy in HBM. (This also ensures
  side-input broadcasts such as `matmul(x, w) + broadcast(bias)` fold into `add(h, bias[d1])`
  before `SF1` even runs.)
- **Consumer views (`anything → transpose / size-1 reshape`):** fold into the producer's
  `out_accesses` when the producer is single-use and the view introduces **no new axes**.
  Expanding consumer views (`reduction → broadcast`) are deliberately **excluded** so reductions
  are never recomputed along a broadcast axis.

Separating `FoldViews` from `FuseKernels` keeps always-win canonicalization distinct from
cost-driven compute fusion (`SF1–SF3`), matching MLIR Linalg / IREE practice.

**Implemented:** `mkg.broadcast` as a producer view. It is folded while `mkg` is lowered, so no view
kernel ever exists: a kernel that reads a broadcast gets the operand's own access map (`[d2]` for a
gain, `[d0]` for a scale per row), and an `mkg.const` becomes an `mkf.const` in the body. A broadcast
that is itself a graph output is rejected. `FoldViews` as a separate pass will be needed once
`transpose` and `reshape` exist.

## Structural Fusion Rules (`SF1–SF3`)

### SF1. Epilogue fusion

**Problem.** An elementwise op after a reduction would read the whole result back from HBM just to
apply a trivial function.

**Legality.**

- `C`'s body contains only `ElementwiseOpInterface` ops.
- `C`'s input access map for the shared tensor aligns bijectively with `P`'s output access map, and
  `C` introduces no extra axes outside that aligned tensor (preventing recomputation of `P` across
  a consumer broadcast axis).
- Both kernels share one device, and merging creates no cycle in `mkg.graph`.

**Policy (V1):** fuse when the producer's result has a single user (single-result, single-use `P`,
which also guarantees dominance and cycle freedom when placing the fused kernel at `C`'s position).

**TODO (post-V1 relaxations):**

- **Multi-use producers:** support multi-output fusion (retaining `P`'s result as an extra
  `mkf.yield` + `out_access` when it carries the shared free axes, guarded by a graph cycle check)
  and rematerialization/duplication for cheap elementwise producers (e.g., `mkf.cast`).
- **Multi-result producers:** index the fused edge by `(prod_res_idx, c_opd_idx)` rather than
  assuming result `0`, preserving any other live results of `P` on the merged kernel.

**Result.** `C`'s ops move after `P`'s reduction. The shared value becomes a virtual tensor; the
moved ops sit in the epilogue (their fields no longer carry `d2` and depend on the `d2` reduction).

```text
h = mkf.kernel (x, w1) [
  in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]]
] : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
  ^body(a: mkf.field <{d0, d2}, f16>, b: mkf.field <{d1, d2}, f16>):
    v0 = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>
    v1 = mkf.cast (v0) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
    mkf.yield (v1)
}

r = mkf.kernel (h) [
  in_accesses: mkf.accesses [[d0, d1]],
  out_accesses: mkf.accesses [[d0, d1]]
] : (mkg.tensor <[B, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
  ^body(a: mkf.field <{d0, d1}, f16>):
    v0 = mkf.relu (a) : mkf.field <{d0, d1}, f16>
    mkf.yield (v0)
}
```

becomes:

```text
r = mkf.kernel (x, w1) [
  in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]]
] : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
  ^body(a: mkf.field <{d0, d2}, f16>, b: mkf.field <{d1, d2}, f16>):
    v0 = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>
    v1 = mkf.cast (v0) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
    v2 = mkf.relu (v1) : mkf.field <{d0, d1}, f16>
    mkf.yield (v2)
}
```

### SF2. Elementwise & prologue fusion

Example: `RMSNorm → MatMul` (`x^2` before `reduce<add>`, and `x * gamma` before `contract`).

**Problem.** Two elementwise kernels in a row—or an elementwise op feeding a reduction (`x * gamma`
into `contract`)—would materialize an entire `[B, 4096]` tensor to HBM just to multiply by a small
vector.

**Legality.**

- `P`'s body contains only `ElementwiseOpInterface` ops.
- `C` is any kernel (elementwise or reduction) whose access map for `P`'s result aligns with `P`'s
  output axes.
- Both kernels share one device, and merging creates no cycle in `mkg.graph`.

**Policy.** Always fuse elementwise → elementwise chains when single-use. For elementwise →
reduction (prologue/mainloop fusion), fuse when recomputation across `C`'s free axes is cheaper
than an HBM round-trip (e.g. cheap casts, squaring, or scaling by a 1D vector like `gamma[d2]`).

**Implemented:** single-use, single-result elementwise producers. Every elementwise op there is so far
is cheap to recompute, so there is no cost test yet.

### SF3. Shared-stream fusion

Example: `RMSNorm → MatMul` (after `mkg`'s Rule `AR1` invariant-scale hoisting in
[`AlgebraicRewrites.md`](../../dialect-mkg/docs/AlgebraicRewrites.md)).

**Problem.** Two reductions over the same input (`sum_k(x^2)` and `contract(x * gamma, W)`) would
each load `x` from HBM separately.

**Legality.**

- Both kernels contain `ReduceOpInterface` ops and share an input (or one feeds the other without
  routing a free output axis of `P` into a reduced axis of `C`—which structurally blocks fusing
  `MatMul1 → MatMul2`).
- After remapping, their accesses agree on the shared input's axes, and the merged kernel passes
  the `mkf.kernel` verifier with a consistent free/reduced axis split.
- Both kernels share one device, and merging creates no cycle in `mkg.graph`.

**Policy.**

- **1-pass shared-stream merges (independent reductions sharing an input):** fuse (e.g., commuted
  `RMSNorm → MatMul`, where both `sum_k(x^2)` and `contract(x * gamma, W)` run in a single pass
  over `d2`).
- **2-pass dependent merges (one reduction feeds another over the same axis):**
  - **Fuse** when both kernels share the same free axes (no new wide grid fan-out—e.g., standalone
    `RMSNorm`, `LayerNorm`, or `Softmax`), because Pass 0 runs once per row and avoids writing the
    intermediate to HBM.
  - **Decline** when the consumer introduces a wide new free axis (e.g., uncommuted
    `RMSNorm → MatMul` with wide `N`), because duplicating a memory-bound Pass 0 across every
    `N`-tile burns L2 bandwidth with idle Tensor Cores; leaving them as two `stream_step`-pipelined
    kernels is faster (unless the consumer's new free axis is streamed so Pass 0 hoists once).

**Implemented:** the 1-pass case, and only when one kernel feeds the other *and* they share an input.
`RMSNorm → gate`, for example: the norm's `inv_rms` is used in the gate's epilogue, and both read `x`.
Two kernels that only share an input, with no edge between them, are not merged yet. Dependent
reductions are always declined.

**Result.** One kernel performing both reductions over a shared reduced axis `d2`, loading `x`
once (for 1-pass merges).

## Conditions that apply to every rule

- **Change of dtype.** Fusion never reorders an op relative to `mkf.cast`. Every reduction outputs
  its accumulation dtype, and every narrowing is an explicit `mkf.cast`, so rounding order is fixed
  by the IR (Criterion 2).
- **Consistent free/reduced axes (downstream schedulability).** A fusion is legal only if the
  merged kernel passes `KernelOp::verify` and does not map a free output axis of one reduction into
  a reduced axis of another. For multi-output fusion, every yielded field must carry the kernel's
  shared free axes so downstream `dialect-mks` can tile those free axes into disjoint grid writes
  (S3 in [`dialect-mks/docs/Design.md`](../../dialect-mks/docs/Design.md#7-verifier-specification-verify_scheduled_graph)).
- **Results with several users.** Multi-output fusion (keeping `P`'s yield alongside `C`'s) is
  structurally legal when `P`'s yield carries the shared free axes; V1 policy declines multi-use
  fusion by default to keep schedules simple.

## Views & what is not fused here

- **Transpose, broadcast, and size-1 reshape** are folded into `mkf.kernel` access maps (`[d2, d1]`,
  `[d2]`, or pinned `0` for size-1 dimensions) by `FoldViews`—no op and no copy needed (except
  consumer-side `reduction → broadcast`, which stays unfused to avoid recomputing the reduction).
- **General reshape** is **not** folded into access maps (div/mod would break exact box footprints
  in `mks`); contiguous reshapes are lowered to zero-copy buffer reinterpretations at `mks → mkt`.
- **Two contractions in sequence (`MatMul1 → MatMul2`)** cannot fuse because `MatMul1`'s free
  output axis `d1` becomes `MatMul2`'s reduced axis `d2`. Each Task of `MatMul2` needs tiles
  produced by multiple SMs, so the intermediate crosses via HBM and cross-SM Events.

## Order of application

Views are folded first, followed by `FuseKernels`, which runs the rules to a fixed point in priority
order: **elementwise chains & `SF1` (epilogue) → `SF2` (prologue) → `SF3` (shared-stream)**, so an elementwise op between two reductions attaches to
the producer's epilogue (0× recomputation) rather than the consumer's prologue.

## How phases are represented

A kernel's body is a flat SSA DAG of `mkf.field` ops—there is no explicit `prologue` or `epilogue`
region. Task phases (prologue, stream passes with demand-driven input loading, inter-pass, and
epilogue) are derived deterministically in `dialect-mks` from the scheduled axes and reduction
depths (see [`dialect-mks/docs/Design.md` §4](../../dialect-mks/docs/Design.md#4-demand-driven-task-phase-derivation)).
