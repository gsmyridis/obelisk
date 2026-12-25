# `mkf` Dialect Design

`mkf` (`mkfuse`) is Obelisk's **schedule-free, target-independent** middle IR for structural fusion,
sitting between whole-tensor graph math (`mkg`) and scheduling (`mks`) / persistent execution
(`mkt`). It is a **loop-free, value-semantic, iteration-space IR**.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). Fusion rules are detailed in
[`FusionRules.md`](FusionRules.md). Scheduling (`mks.schedule`), demand-driven task phase
derivation, box-footprint / static-event analysis, and bufferization live in
[`dialect-mks/docs/Design.md`](../../dialect-mks/docs/Design.md).

---

## 1. Pipeline Position & Crate Boundary

Obelisk enforces the boundary between schedule-free math and target-informed scheduling directly in
the dialect and Cargo crate graph:

1. **Target-independent, schedule-free (`mkg` → `mkf`):**
   - `mkg`: whole-tensor math, symbolic shape verification, explicit algebraic rewrites.
   - `mkf`: lower each `mkg` op into an `mkf.kernel`, run structural fusion. `dialect-mkf` depends
     only on `common` and `dialect-mkg`—it cannot reference schedules, tile sizes, or `TargetSpec`.
2. **Target-informed scheduling in target-neutral IR (`mks` → `mkt`):**
   - `mks`: attaches `schedule: mks.schedule <...>` onto `mkf.kernel`'s `attr_dict` without
     duplicating `mkf` ops or types, then runs schedule verification (S1–S5), phase derivation, and
     box-footprint / static-event analysis.
   - `mkt`: lowers scheduled kernels to Task families, Event families, logical HBM buffers, and
     isolated `mkt.role` blocks, then runs race- and deadlock-freedom verification.
3. **Target-locked lowering (`mkgen → Mojo`):**
   - Emits architecture-specific GPU instructions (TMA, `mbarrier`, WGMMA/`tcgen05`, TMEM, SMEM
     swizzles, SM placement).

---

## 2. Core Representation & Rationale

### 2.1 Reuse `mkg.graph` and `mkg.tensor` between kernels

`mkf` does **not** introduce a new outer graph op or a duplicate HBM tensor type. `mkf.kernel` ops
live directly inside `mkg.graph` and consume/produce `mkg.tensor` values.

- **Why:** `mkg.graph` already enforces `IsolatedFromAbove` and checks that every symbolic dimension
  is bound by an input. Reusing it avoids boilerplate and enables incremental `mkg → mkf` lowering
  (mixing `mkg` and `mkf` ops during lowering passes).

### 2.2 Positional axes (`d0`, `d1`, `d2`, …)

Each `mkf.kernel` operates over a dense iteration space `d0..d{N-1}`, where each axis is identified
internally by a positional `AxisId(u8)` (`0..AxisId::MAX`, with `AxisId::MAX = 32`, printed
canonically as `d0`, `d1`, …). Axis extents (`common::Dim`) are **not** duplicated in a header
attribute; like MLIR `linalg.generic`'s `getStaticLoopRanges()`, `KernelOp::axis_dims` derives them
on demand from `in_accesses`, `out_accesses`, and the outer `mkg.tensor` shapes.

- **Why positional IDs instead of local string names (`i`, `j`, `k`)?**
  1. **Canonical alpha-equivalence in Pliron:** `mkf.field <{d0, d2}, f16>` is globally interned in
     Pliron's `Context`. Positional IDs ensure two structurally identical kernels share identical
     interned types and attributes, preserving CSE and deduplication.
  2. **`O(1)` bitset algebra:** `AxisSet` is a `u32` bitmask supporting up to 32 axes (`AxisId::MAX`).
     Every union, intersection, difference, subset, broadcast, epilogue, and reduction check runs in
     a few CPU instructions without heap allocation. `FieldType` and `AxisSetAttr` store `AxisSet`
     directly (making them `Copy` and zero-alloc, printed with `{...}` for unordered sets); ordered
     lists (`AccessMap`) store `Vec<AccessEntry>` (printed with `[...]`).
  3. **Capture-free fusion:** fusing a producer into a consumer computes a fixed positional lookup
     table `remap: [Option<AxisId>; 32]`—impossible to suffer string variable-capture bugs or
     fresh-name minting.

### 2.3 One new type: `mkf.field <{axes}, dtype>`

Inside an `mkf.kernel`, every SSA value—block argument, intermediate, scalar constant (`{}`), or
yielded output—has type `mkf.field <{d0, d2}, f16>`: an **unordered** `AxisSet` of distinct
`AxisId`s plus a `common::DType`.

- **Why unordered `AxisSet` (no dimension order inside `mkf.field`)?**
  Inside a kernel body, every op matches axes by `AxisId` (`d0`, `d1`, `d2`), never by position.
  Dimension order only exists at the HBM boundary (`in_accesses` / `out_accesses`, which map
  positional `mkg.tensor` dimensions to `AxisId`s) and later in `mks` / `mkt` (which choose loop
  nest and tile memory layouts). Storing an unordered `AxisSet` makes `mkf.field <{d1, d2}, f16>`
  and `mkf.field <{d2, d1}, f16>` intern to the **same** Pliron `TypeHandle`, prints canonically in
  ascending axis order with set braces `{...}` (visually distinct from ordered `[...]` lists), and
  eliminates spurious axis-order mismatches in contractions and fusion.
- **Why not reuse `mkg.tensor` inside the body?**
  1. **Positional shapes lose axis identity:** for a square weight `[4096, 4096]`, `mkg.tensor`
     cannot distinguish `[d2, d1]` from transposed `[d1, d2]`.
  2. **Broadcasting breaks:** in `RMSNorm → MatMul`, multiplying `x[d0, d2]` (`[B, 4096]`) by `inv_rms[d0]`
     (`[B]`) fails right-aligned positional broadcasting, and `[4096, 4096] * [4096]` is ambiguous.
     With `mkf.field`, broadcasting matches by `AxisId` unambiguously.
  3. **Local verification:** every op checks its operand and result axes in `O(1)` without walking
     backwards to the kernel header.
  4. **Type-enforced boundary:** prevents accidentally passing an HBM `mkg.tensor` straight to
     `mkf.contract` or leaking an internal value out of `mkf.kernel`, and drops redundant `Device`
     and shape annotations inside a single-device kernel.
- **Why `mkf.field` instead of `mkf.vtensor`?**
  `CONTEXT.md` defines a _virtual tensor_ as a value never stored in HBM—a storage outcome of
  fusion. Inside `mkf.kernel`, block arguments (`a` from `x`) and yielded values (`rel` to `r`)
  _do_ correspond to HBM tensors, yet share the exact same type as intermediates and rank-0 scalars
  (`mkf.field <{}, f32>`). Mathematically, every value in the body is a _field_ mapping a subset of
  the kernel's axes to scalars of `dtype`.

### 2.4 `mkf.kernel` container, `mkf.yield`, & access maps

`mkf.kernel` implements `OneRegionInterface`, `SingleBlockRegionInterface`,
`IsolatedFromAboveInterface`, and `SingleDeviceInterface`, holding a single `^body` block
terminated by `mkf.yield`:

```text
r = mkf.kernel (x, w1) [
  in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]]
] : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
  ^body(a: mkf.field <{d0, d2}, f16>, b: mkf.field <{d1, d2}, f16>):
    ...
    mkf.yield (rel)
}
```

- **Header attributes (`attr_dict`):**
  - `in_accesses`: `mkf.accesses [[...], ...]` (`AccessesAttr`, one ordered access map per operand).
  - `out_accesses`: `mkf.accesses [[...], ...]` (`AccessesAttr`, one ordered access map per result).
  - Keeping the standard Pliron `attr_dict` in `mkf.kernel`'s format lets downstream dialects (such
    as `dialect-mks` attaching `schedule: mks.schedule <...>`) compose attributes onto `mkf.kernel`
    with zero changes to `dialect-mkf`.
- **Non-redundancy split (boundary vs. interior):**
  - Outer `mkg.tensor` operands/results own **shapes (`Dim`)**, HBM dtypes, and `Device`.
  - `in_accesses` / `out_accesses` own the **ordered** mapping from positional tensor dimensions to
    kernel `AxisId`s (and pinned `0`s)—encoding transposes and broadcasts.
  - Inner `mkf.field` values own only the **unordered** `AxisSet` they vary over + their `DType`.
- **Why a math + fusion IR needs access maps:** despite the word _access_, in `mkf` an access map
  has nothing to do with GPU memory layout or tiling—it is pure mathematical subscripting (what MLIR
  Linalg calls `indexing_maps`), i.e. the indices in Einstein notation
  $C[d_0, d_1] = \sum_{d_2} A[d_0, d_2] \cdot W[d_2, d_1]$:
  1. **Specifies the math:** for square `[4096, 4096]` inputs, `in_accesses` is what distinguishes
     $X \cdot W$ (`[[d0, d2], [d2, d1]]`), $X \cdot W^T$ (`[[d0, d2], [d1, d2]]`), and $X^T \cdot W$
     (`[[d2, d0], [d2, d1]]`), folding transposes into kernels at zero cost.
  2. **Disambiguates broadcasting:** maps `gamma[d2]` vs `inv_rms[d0]` unambiguously even when
     dimensions have equal extent (e.g. `B == 4096`).
  3. **Drives fusion:** aligning a producer's `out_accesses` with a consumer's `in_accesses`
     computes the positional axis remap for `inline_producer` and immediately proves why
     `MatMul1 → ReLU` fuses (free `[d0, d1]` → free `[d0, d1]`) while `MatMul1 → MatMul2` does not
     (free `d1` → reduced `d2`).
  4. **Bridges `mkg.tensor` to `mkf.field`:** adapts raw positional HBM shapes (including size-1
     dimensions) to axis-indexed fields inside the body, while letting `mks` later derive exact box
     footprints from the same header with no raising (Criterion 1).
- **Access map grammar (V1) — projected permutations with pinned zero:** each tensor dimension binds
  to either:
  - an `AxisId` (`d0`, `d1`, …), appearing at most once per access map, OR
  - `0` (**pinned zero** for a size-1 tensor dimension—covers size-1 broadcasts like `[0, d1]` on
    `[1, 4096]` and `keepdim` outputs like `[d0, 0]` on `[B, 1]`). Pinned `0`s are stripped at the
    kernel boundary when forming `mkf.field`, avoiding dummy size-1 axes that would pollute
    elementwise axis unions, fusion, and downstream schedules.
  - _(Future extension when needed: `d_a + const_offset` for unit-stride slices, preserving exact
    box footprints.)_

  **Why is this called a _projected permutation_?** Borrowed from MLIR Linalg
  (`AffineMap::isProjectedPermutation(allowZeroInResults = true)`), the name describes the two
  operations the map may apply to the kernel's iteration axes `(d0, d1, d2)`:
  **projection** (drop unused axes, keeping a subset) and **permutation** (reorder the kept axes,
  using each axis at most once):

  | Pattern           | Example on `(d0, d1, d2)`  | Allowed? | Reason                                  |
  | ----------------- | -------------------------- | -------- | --------------------------------------- |
  | Identity / subset | `[d0, d1]`                 | Yes      | Projects out `d2`, keeps order          |
  | Transpose         | `[d2, d1]`                 | Yes      | Projects out `d0`, permutes `(d1, d2)`  |
  | Broadcast         | `[d2]` or `[0, d1]`        | Yes      | Drops unused axes (optional pinned `0`) |
  | Diagonal          | `[d0, d0]`                 | **No**   | Repeats `d0` (not a permutation)        |
  | Stencil / conv    | `[d0 + d1]` or `[2*d0+d1]` | **No**   | Linear combination / scaling of axes    |
  | Reshape           | `[d0 / 64, d0 % 64]`       | **No**   | Non-linear div/mod                      |

  Because each tensor dimension is governed by **at most one independent axis**, fusion alignment in
  `mkf` is a 1-to-1 axis lookup table and downstream Task footprints in `mks` are exact axis-aligned
  boxes (no diagonals, skews, or polyhedral solver), while covering virtually every transformer/LLM
  op.

- **Why both `in_accesses` and `out_accesses` in the header?**
  Fusion alignment and downstream footprint/event analysis inspect only the header in
  `O(operands + results)` without walking the kernel body, and pinned `0` output dimensions stay
  explicit.
- **Block arguments & yield:** block arguments mirror operands 1-to-1 with type
  `mkf.field <{axis_set(in_accesses[p])}, operand_dtype[p]>`. `mkf.yield` mirrors results 1-to-1;
  each yielded field's `AxisSet` and dtype must match `out_accesses[r].axis_set()` and the result
  `mkg.tensor` dtype.

### 2.5 Body ops & interfaces (flat SSA DAG, first-class contractions)

All body ops operate directly on `mkf.field` values—no loops, no scalarization of contractions, and
no nested elementwise regions. Structural passes match two interfaces rather than concrete op names:

- **`ElementwiseOpInterface`**: single `mkf.field` result, all `mkf.field` operands (0 or more),
  result `AxisSet == union(operand AxisSets)`.
- **`ReduceOpInterface`**: single `mkf.field` result, all `mkf.field` operands, shared attribute
  `reduce_axes: AxisSetAttr` (non-empty subset of operand axes), result
  `AxisSet == union(operand AxisSets) \ reduce_axes`.

| Op                                     | Status          | Meaning                                                                                    | Result axes                  | Interface                |
| -------------------------------------- | --------------- | ------------------------------------------------------------------------------------------ | ---------------------------- | ------------------------ |
| `mkf.contract (a, b) reduce {d2}`      | **Implemented** | Bilinear contraction $\sum_{d2} a \cdot b$; result dtype IS the **accumulation dtype**     | `(axes(a) ∪ axes(b)) \ {d2}` | `ReduceOpInterface`      |
| `mkf.cast (a) : (...) -> (...)`        | **Implemented** | Explicit dtype conversion (`verifier = "succ"`, checked by `ElementwiseOpInterface`)       | `axes(a)`                    | `ElementwiseOpInterface` |
| `mkf.relu (a) : mkf.field <...>`       | **Implemented** | Unary `max(a, 0)` (identical operand and result `FieldType`)                               | `axes(a)`                    | `ElementwiseOpInterface` |
| `mkf.reduce <add> (a) reduce {d2}`     | **Implemented** | Unary reduction; the result dtype is the accumulation dtype (`max` is planned)             | `axes(a) \ {d2}`             | `ReduceOpInterface`      |
| `mkf.rsqrt (a)`, `mkf.silu (a)`        | **Implemented** | Unary `1 / sqrt(a)` and `a · sigmoid(a)`                                                   | `axes(a)`                    | `ElementwiseOpInterface` |
| `mkf.add (a, b)`, `mkf.mul (a, b)`     | **Implemented** | Binary elementwise (broadcasts by `AxisId`)                                                | `axes(a) ∪ axes(b)`          | `ElementwiseOpInterface` |
| `mkf.const <val>`                      | **Implemented** | Kernel-wide scalar constant                                                                | `{}`                         | `ElementwiseOpInterface` |

- **Why keep `mkf.contract` first-class?** Satisfies **Criterion 1 (no raising)**: contractions
  survive fusion intact all the way to `mkt` / `mkgen` WGMMA and `tcgen05` lowering, avoiding
  MLIR Linalg's scalar-body contraction re-matching.
- **Why flat elementwise ops with `ElementwiseOpInterface` instead of `mkf.map<fn>` or nested
  scalar `elem { ... }` regions?**
  - Compared to a single mega-op `mkf.map<fn>`, separate ops give each op an exact Pliron arity and
    dtype verifier (`cast` changes dtype, `mul` requires matching operand dtypes, `const` has 0
    operands), while fusion and downstream phase analysis match only `ElementwiseOpInterface`
    ("structure, not identity").
  - Compared to nested scalar `elem` regions, flat ops avoid a 3rd region nesting level, avoid a
    second fusion pass to merge adjacent `elem` regions, and allow values to be shared directly
    across ops.
- **No implicit dtype promotion:** `mkg.matmul` lowers with an explicit accumulation dtype (e.g.
  `f32`) to `mkf.contract : mkf.field <..., f32>` followed by `mkf.cast` when narrowing back to
  `f16`. Every rounding boundary is fixed in the IR (Criterion 2).

---

## 3. Concrete Schedule-Free IR Examples

### 3.1 Two-Layer MLP: `MatMul → ReLU → MatMul` (after lowering + `SF1` epilogue fusion)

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
      out_accesses: mkf.accesses [[d0, d1]]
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
      out_accesses: mkf.accesses [[d0, d1]]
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

### 3.2 `RMSNorm → MatMul` (1-pass via explicit `mkg` commutation)

To achieve a single pass over `x` without violating Criterion 2, an **explicit, toggleable `mkg`
algebraic rewrite** commutes `inv_rms[i]` past `MatMul`:

$$Y_{i,j} = r_i \cdot \sum_{k} (x_{i,k} \cdot \gamma_k) W_{k,j}$$

Because the numerical change (different rounding / `f16` dynamic-range behavior vs `bf16`) happens
explicitly in `mkg`, `mkf` fusion (`SF2` + `SF3`) remains strictly semantics-preserving and produces one
fused kernel:

```text
y = mkf.kernel (x, g, w) [
  in_accesses: mkf.accesses [[d0, d2], [d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]]
] : (mkg.tensor <[B, 4096], bf16, gpu:0>,
     mkg.tensor <[4096], bf16, gpu:0>,
     mkg.tensor <[4096, 4096], bf16, gpu:0>)
    -> (mkg.tensor <[B, 4096], bf16, gpu:0>) {
  ^body(x: mkf.field <{d0, d2}, bf16>,
        g: mkf.field <{d2}, bf16>,
        w: mkf.field <{d1, d2}, bf16>):
    xf   = mkf.cast (x) : (mkf.field <{d0, d2}, bf16>) -> (mkf.field <{d0, d2}, f32>)
    sq   = mkf.mul (xf, xf) : mkf.field <{d0, d2}, f32>
    ss   = mkf.reduce <add> (sq) reduce {d2} : mkf.field <{d0}, f32>
    xg   = mkf.mul (x, g) : mkf.field <{d0, d2}, bf16>
    acc  = mkf.contract (xg, w) reduce {d2} : mkf.field <{d0, d1}, f32>

    invk = mkf.const <0.000244140625> : mkf.field <{}, f32>
    eps  = mkf.const <1.0e-5> : mkf.field <{}, f32>
    mean = mkf.mul (ss, invk) : mkf.field <{d0}, f32>
    var  = mkf.add (mean, eps) : mkf.field <{d0}, f32>
    r    = mkf.rsqrt (var) : mkf.field <{d0}, f32>
    sc   = mkf.mul (acc, r) : mkf.field <{d0, d1}, f32>
    out  = mkf.cast (sc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>)
    mkf.yield (out)
}
```

This is the kernel with AR1 only. AR2 also folds `g` into `w`, which removes the operand `g` and the
op `xg`, so `contract` reads `x` directly.

### 3.3 SwiGLU block (two kernels)

`y = x + (silu(n @ Wg) * (n @ Wu)) @ Wd` with `n = rms_norm(x)` becomes, after both rewrites:

```text
g = mkf.kernel (x, wu', wg') {           // one pass over d2 = 2048
  ss         = reduce<add> (cast(x)^2)   //   {d0}
  r          = rsqrt (ss / 2048 + eps)
  up, gate   = contract (x, wu'), contract (x, wg')
  yield silu (cast (gate * r)) * cast (up * r)
}
y = mkf.kernel (g, wd, x) {              // one pass over d2 = 6144
  yield x + cast (contract (g, wd))      //   x is read as [d0, d1]: a side input
}
```

The three reductions of the first kernel share `x` (SF3). Everything after them is epilogue (SF1).

_(If exact un-commuted `RMSNorm → MatMul` is requested instead, the same IR also represents both a
2-pass single kernel and a split `inv_rms` + prologue-fused MatMul.)_

---

## 4. Views & Dynamic Routing (MoE) Readiness

- **Views:** `transpose`, `broadcast`, and size-1 `reshape` fold directly into `mkf.kernel` access
  maps at zero cost via a dedicated `FoldViews` canonicalization pass before `FuseKernels` (see
  [`FusionRules.md`](FusionRules.md)). Contiguous general `reshape` stays out of `mkf` access maps
  (avoids div/mod breaking exact box footprints in `mks`) and lowers to a zero-copy buffer
  reinterpretation at `mks → mkt`. `slice` (`d_a + c`) and `concat` (disjoint-slice destination
  writes at bufferization) wait until a workload requires them.
- **Dynamic routing (MoE):** `mkf.kernel` stays strictly static projected-permutation. When dynamic
  routing is added, dynamism is quarantined (Criterion 6) in an isolated `mkf.ragged_region`
  wrapping the expert MLPs over contiguous gathered segments `x_sorted` (so TMA loads stay
  contiguous), lowered in `mkt` to a fixed-worker pool exposing one static-count completion event
  to the outer static graph.

---

## 5. Verifier Specification (`dialect-mkf`)

All checks are `O(ops + rank)` structural/algebraic checks in Rust (no SMT solver):

1. **Accesses (`AccessesAttr` / `mkf.accesses`), `AxisSetAttr` (`mkf.axis_set`), & `FieldType` (`mkf.field`):**
   - No repeated `AxisId` within a single `AccessMap`; `FieldType` and `AxisSetAttr` store an
     unordered `AxisSet` (duplicates are rejected at parse time and cannot exist in memory).
   - Multiple pinned `0`s are allowed in one `AccessMap`.
2. **Kernel header (`KernelOp`):**
   - Required attributes `in_accesses` and `out_accesses` are present.
   - All operands and results are `mkg.tensor` on a single device (`SingleDeviceInterface`).
   - `in_accesses` / `out_accesses` counts match operands / results, and each access map's rank
     matches its tensor's rank.
   - All occurrences of any `AxisId` across `in_accesses` and `out_accesses` agree on the same
     `common::Dim` extent; every pinned `0` maps to `Dim::Static(1)`.
   - The union of referenced axes is dense `0..num_axes` (no gaps such as `d0, d2` without `d1`).
   - _(Bound symbolic dimensions and positive static extents are already checked by `mkg.graph` and
     `mkg.tensor`.)_
3. **Kernel body & terminator (`KernelOp` + `YieldOp`):**
   - Single region with a single block (`OneRegionInterface`, `SingleBlockRegionInterface`).
   - Body block arguments match `in_accesses` (as `AxisSet`s, minus pinned `0`s) + operand dtypes.
   - Body ends in `mkf.yield`, whose operands match `out_accesses` (as `AxisSet`s, minus pinned
     `0`s) + result dtypes; `YieldOp` verifies it sits directly inside an `mkf.kernel`.
   - Body walk verifies `IsolatedFromAbove` (no operand defined outside the kernel), every body op
     result has type `mkf.field`, and every result axis is `< num_axes`.
4. **Body ops & interfaces:**
   - `ElementwiseOpInterface`: one `mkf.field` result, all `mkf.field` operands, result `AxisSet`
     equals union of operand `AxisSet`s.
   - `ReduceOpInterface`: one `mkf.field` result, all `mkf.field` operands, non-empty `reduce_axes`
     subset of operand axes, result `AxisSet` equals operand union minus `reduce_axes`.
   - `mkf.contract`: 2 operands with matching `DType`, every reduced axis appears in **both**
     operands, result `AxisSet` equals `(axes(lhs) ∪ axes(rhs)) \ reduce_axes`.
   - `mkf.cast`: 1 operand, verified by `OneOpdInterface`, `OneResultInterface`, and
     `ElementwiseOpInterface` (`verifier = "succ"`).
   - `mkf.relu`: 1 operand, result has identical `FieldType` (`SameOperandsAndResultType`).

---

## 6. Prior Art & Rejected Alternatives

| Alternative                                              | Why rejected                                                                               | Criterion |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------ | --------- |
| MLIR `linalg.generic` (scalar body)                      | Scalarizes matmul into `mulf + addf`, forcing backend contraction re-matching.             | 1         |
| Modular MAX `MAP` (opaque kernels + scalar `!map.index`) | Treats matmul as a black box; cannot expose axes/footprints for megakernel events.         | 1, 5      |
| Mirage `threadblock::Graph` (baked tile shapes)          | Bakes `grid_dim`/`forloop_range` into tensor shapes inside the graph.                      | 2         |
| Polyhedral (ISL) / Equality saturation in `mkf`          | Heavy overkill without stencils; e-graphs risk hidden FP rounding changes.                 | 2, scope  |
| Nested scalar `elem { ... }` regions inside `mkf.kernel` | Adds a 3rd nesting level and requires a separate region-fusion pass; blocks value sharing. | scope     |
