# `mkg` Dialect Design

`mkg` (`mkgraph`) is Obelisk's **frontend whole-tensor graph IR**. It represents a complete neural
network computation as a pure, typed, acyclic dataflow graph over immutable, always-ranked tensors.
It knows nothing about tiling, schedules, shared memory, warps, or persistent execution -- its sole
responsibility is capturing exact mathematical intent, verifying shapes and device placement
statically, hosting explicit algebraic rewrites, and serving as the outer program container for
downstream dialects (`mkf`, `mks`).

Shared terms ("Dimension" vs. "Axis", "Kernel", "Virtual tensor", etc.) are defined in
[`CONTEXT.md`](../../../../CONTEXT.md). Graph-level algebraic rewrites (such as commuting
reduction-invariant scales past linear ops) are specified in
[`AlgebraicRewrites.md`](AlgebraicRewrites.md). Downstream lowering into iteration-space kernels
lives in [`dialect-mkf/docs/Design.md`](../../dialect-mkf/docs/Design.md).

---

## 1. Pipeline Position & Crate Boundary

Obelisk enforces progressive lowering in its Cargo dependency graph:

```text
  Python frontend (obelisk)
             │
             ▼
       dialect-mkg          ◀── Target-independent, schedule-free whole-tensor math
       (depends only on         Symbolic shape & device verification; algebraic rewrites
        common + pliron)
             │
             ▼
       dialect-mkf          ◀── Iteration-space kernels (`mkf.kernel`) inside `mkg.graph`
             │                  Structural fusion; still target-independent & schedule-free
             ▼
       dialect-mks          ◀── Attaches `mks.schedule` onto `mkf.kernel` inside `mkg.graph`
             │                  Schedule verification, phase derivation, event planning
             ▼
       dialect-mkt          ◀── Persistent task & event families, HBM buffers, `mkt.role`
             │
             ▼
      mkgen → Mojo          ◀── Target-locked GPU codegen (Hopper sm_90a, etc.)
```

`dialect-mkg` depends **only** on `common`, `pliron`, `pliron-derive`, `arrayvec`, and `thiserror`
([`Cargo.toml`](../Cargo.toml)). By construction, no `mkg` type, op, or verifier can reference
`mkf` axes, `mks` schedules, tile sizes, or `TargetSpec`.

### Dual Role of `mkg.graph` and `mkg.tensor`

`mkg` is not discarded when lowering to `mkf` or `mks`. Instead, **`mkg.graph` remains the outer
program container** and **`mkg.tensor` remains the inter-kernel HBM value type** all the way from
frontend construction through fusion (`mkf`) and scheduling (`mks`), until `mks → mkt` lowers the
graph into logical HBM buffers and persistent task families:

- **In `mkg`:** `mkg.graph` contains whole-tensor ops (`mkg.matmul`, `mkg.relu`, …).
- **In `mkf`:** `mkg.graph` contains `mkf.kernel` ops consuming and producing `mkg.tensor` values
  (and may temporarily mix `mkg` and `mkf` ops during incremental lowering).
- **In `mks`:** `mkg.graph` contains scheduled `mkf.kernel` ops (with `mks.schedule` attached) plus
  inter-kernel `mkg.tensor` edges over which box-footprint and static-event analysis run.

---

## 2. Type System

`mkg` defines a single dialect type, `mkg.tensor`, built on three shared primitives in
[`compiler/dialects/common`](../../common/src/lib.rs): `Dim`, `DType`, and `Device`.

### 2.1 `mkg.tensor`

Defined in [`types/tensor.rs`](../src/types/tensor.rs).

```text
mkg.tensor <[dim_0, dim_1, ...], dtype, device>
```

Examples:

```text
mkg.tensor <[B, 4096], f16, gpu:0>      // 2D activation with symbolic batch dimension B
mkg.tensor <[4096, 4096], f16, gpu:0>   // 2D static weight matrix
mkg.tensor <[2, 1, 4, 8], bf16, gpu:0>  // 4D batched tensor
mkg.tensor <[], f32, cpu:0>             // rank-0 scalar tensor (e.g. dot product output)
```

Properties:

- **Immutable value semantics:** `mkg.tensor` represents a mathematical value, not a mutable
  memory allocation. There are no strides, padding, memory layouts, alignment attributes, or
  aliasing annotations in `mkg`. Layout and buffer lifetime decisions belong to `mks`/`mkt` and
  `mkgen`.
- **Always ranked:** Every `mkg.tensor` carries a `Vec<Dim>` of known length (`rank()`). Unranked
  tensors (like MLIR's `tensor<*xf32>`) are deliberately absent—see [ADR 1](#adr-1-always-ranked-symbolic-dimensions-with-no-guessing).
- **Interned:** Like all Pliron types, `TensorType::get(ctx, shape, dtype, device)` deduplicates
  structurally equal types in `Context`, making type equality an `O(1)` handle comparison.

### 2.2 Dimensions (`common::Dim`)

Defined in [`common/src/shape.rs`](../../common/src/shape.rs):

```rust
pub enum Dim {
    Static(i64),
    Symbolic(Identifier),
}
```

- **Static dimensions** are non-negative `i64` integers (`0`, `1`, `4096`, …).
  - _Parser-vs-verifier split:_ `Dim`'s parser intentionally accepts negative integers (e.g. `-4`)
    so that malformed IR parses cleanly and fails in `TensorType::verify` with the targeted
    diagnostic `dimension {i} has negative value: -4`, rather than a low-level lexer error.
  - _Overflow check:_ `TensorType::verify` multiplies all static dimensions with `i64::checked_mul`
    and rejects static element counts that overflow `i64`.
  - _Note on zero-sized dimensions:_ `TensorType::verify` permits `Dim::Static(0)` (empty tensors
    can be valid mathematically at the graph level); downstream scheduling/lowering (`mks`/`mkt`)
    restricts scheduled kernels to strictly positive dimensions (`> 0`).
- **Symbolic dimensions** are named identifiers (`B`, `S`, `K`, …), never anonymous wildcards
  (`?`). Two symbolic dimensions are considered equal **if and only if they have the exact same
  identifier**. `mkg` never speculates that `A == B` or that a symbol `A == 1`.

### 2.3 Element Types (`common::DType`)

Defined in [`common/src/dtype.rs`](../../common/src/dtype.rs). `mkg` supports 15 scalar element
types:

| Family           | DTypes                                            |
| ---------------- | ------------------------------------------------- |
| Boolean          | `bool`                                            |
| Signed integer   | `si8`, `si16`, `si32`, `si64`                     |
| Unsigned integer | `ui8`, `ui16`, `ui32`, `ui64`                     |
| Floating point   | `f16`, `bf16`, `f32`, `f64`, `f8E4M3FN`, `f8E5M2` |

### 2.4 Devices (`common::Device`)

Defined in [`common/src/device.rs`](../../common/src/device.rs):

```text
cpu:<u32>    // e.g. cpu:0
gpu:<u32>    // e.g. gpu:0, gpu:1
```

Every `mkg.tensor` carries its placement device in its type, making cross-device transfers explicit
at the type level and allowing every compute op to enforce single-device execution via
[`SingleDeviceInterface`](#41-interfaces).

---

## 3. Graph Container & Caller Contract

Defined in [`ops/graph.rs`](../src/ops/graph.rs).

### 3.1 `mkg.graph` and `mkg.output`

`mkg.graph` is the top-level compilation unit—analogous to a function whose arguments and return
values are all `mkg.tensor`s. Its textual syntax mirrors `builtin.func`:

```text
mkg.graph @<name>: builtin.function <(<in_ty_0>, ...) -> (<out_ty_0>, ...)> [attr_dict] {
  ^entry(<v0>: <in_ty_0>, ...):
    ...
    mkg.output (<r0>, ...)
}
```

- **Signature storage:** Stored in the `mkg_graph_type: TypeAttr` attribute wrapping a
  `builtin.function <(in_tys...) -> (out_tys...)>` type. Both `@name` (`sym_name`) and
  `mkg_graph_type` are printed in the header and omitted from the trailing optional attribute
  dictionary.
- **Single ordinary SSA block:** `mkg.graph` implements `OneRegionInterface` and
  `SingleBlockRegionInterface`. Its single `^entry` block is an **ordinary SSA block**—_not_ an
  MLIR "graph region". Every SSA value must be defined before use, guaranteeing acyclicity and a
  ready-made topological order for every pass.
- **Terminator (`mkg.output`):** Ends the `^entry` block and names the graph's return values:
  ```text
  mkg.output (v2)
  ```
  `OutputOp` implements `IsTerminatorInterface` and `NResultsInterface<0>`, and verifies that its
  immediate parent op is an `mkg.graph` (`GraphVerifyErr::OutputOutsideGraph`).
- **Two-step builder for tracing frontends:** Frontends (such as Obelisk's Python tracer) know
  graph input types up front, but only learn output types after tracing the body. `GraphOp`
  directly supports this workflow:
  1. `GraphOp::new(ctx, name, input_types)` creates the graph with an empty `^entry` block whose
     block arguments match `input_types` and an initially empty result list.
  2. The frontend emits ops into `graph.get_entry_block(ctx)`.
  3. `graph.set_output(ctx, values)` appends `mkg.output`, rejects double-termination
     (`OutputAlreadySet`), checks every returned value is an `mkg.tensor`, and updates the
     signature's result types in one step.

### 3.2 Contract with the Caller

Every verified `mkg.graph` establishes two hard invariants between host runtime and compiled
kernels:

1. **Read-only inputs, fresh non-aliasing outputs:** Inputs are never mutated by the graph, and
   every graph result is backed by a fresh buffer that does not alias any input. (In-place buffer
   reuse for intermediates or explicit mutation ops are lowering concerns, never implicit in
   `mkg`.)
2. **Input-bound symbolic dimensions (zero kernel-side shape checks):** Every `Dim::Symbolic`
   appearing anywhere inside the graph body (including nested regions such as `mkf.kernel`) **must
   appear in at least one input tensor's shape**. When the same symbol (e.g. `B`) appears on
   multiple inputs, those inputs must have equal runtime extents. The host validates symbolic
   bindings **once at launch**, so compiled megakernels never pay runtime shape-check overhead.

### 3.3 Explicit Isolation-From-Above Walk

`GraphOp` declares Pliron's `IsolatedFromAboveInterface`, which in Pliron is declarative and does
not automatically walk nested ops to reject captures. `GraphOp::verify` therefore performs an
explicit preorder walk (`walk_op`) over the entire nested IR tree, verifying for every nested op:

1. Every operand is defined inside a region nested under this `mkg.graph`
   (`GraphVerifyErr::UsesOuterValue`).
2. Every `Dim::Symbolic` on any `mkg.tensor` result is in the set of symbols bound by the graph's
   inputs (`GraphVerifyErr::UnboundSymbol`).

Because `mkg.output`'s operands are body values (or entry block args) and their types must equal
the signature's result types, walking the body automatically covers the graph's results too.

---

## 4. Operations & Interfaces

### 4.1 Interfaces

- **`SingleDeviceInterface`** ([`interfaces.rs`](../src/interfaces.rs)): Custom `mkg` op interface.
  Inspects every `mkg.tensor` operand and result of an operation and verifies they all carry the
  exact same `common::Device`. Reused by `mkg.matmul`, `mkg.relu`, and downstream `mkf.kernel`.
- **`SideEffects`** (`pliron::opts::dce::SideEffects`): Pure tensor ops (`mkg.matmul`, `mkg.relu`)
  implement `has_side_effects(&self, _) -> false`, enabling safe dead-code elimination (DCE) across
  passes (tracked in GitHub issue [#3](https://github.com/gsmyridis/obelisk/issues/3)).

### 4.2 `mkg.matmul`

Defined in [`ops/matmul.rs`](../src/ops/matmul.rs). Computes the matrix product of two tensors
with NumPy/PyTorch-style batch broadcasting and rank-1 vector handling.

```text
%res = mkg.matmul (%lhs, %rhs) : (<lhs_ty>, <rhs_ty>) -> (<res_ty>)
```

Interfaces: `NOpdsInterface<2>`, `OneResultInterface`, `SingleDeviceInterface`,
`SideEffects(false)`.

#### Shape Rules (`MatmulOp::compute_shape`)

The last two dimensions of each operand are the matrix dimensions `[.., M, K] @ [.., K, N] -> [.., M, N]`,
and all leading dimensions are batch dimensions aligned from the right:

1. **No rank-0 scalars:** Both operands must have rank $\ge 1$ (`ShapeError::ScalarInput`).
2. **Rank-1 promotion & squeezing:** A rank-1 LHS `[K]` is treated as a row `[1, K]`; a rank-1 RHS
   `[K]` is treated as a column `[K, 1]`. Any padded `1` is squeezed from the result.
3. **Strict contraction check (no guessing):** The contracted dimensions (`lhs[-1]` and `rhs[-2]`
   after rank-1 expansion) must be **provably equal** (`Dim::Static(k) == Dim::Static(k)` or
   identical `Dim::Symbolic(s) == Dim::Symbolic(s)`). Otherwise `ShapeError::InnerDimMismatch`.
4. **Strict batch broadcasting (literal `1` only):** Aligned leading batch dimensions broadcast
   **only** if one side is the literal `Dim::Static(1)` (`Dim::ONE`), or if both sides are provably
   equal. A symbolic dimension is **never** assumed to equal `1` at runtime, so `[A, M, K] @ [B, K, N]`
   is rejected statically (`ShapeError::BatchDimMismatch`).

| LHS Shape      | RHS Shape    | Result Shape    | Rule Exercised                             |
| -------------- | ------------ | --------------- | ------------------------------------------ |
| `[M, K]`       | `[K, N]`     | `[M, N]`        | Standard 2D GEMM                           |
| `[K]`          | `[K]`        | `[]`            | Vector dot product (rank-0 output)         |
| `[K]`          | `[K, N]`     | `[N]`           | Vector-matrix product (left `1` squeezed)  |
| `[M, K]`       | `[K]`        | `[M]`           | Matrix-vector product (right `1` squeezed) |
| `[B, 4, K]`    | `[K, 16]`    | `[B, 4, 16]`    | Symbolic batch + symbolic contraction      |
| `[1, 4, 8]`    | `[B, 8, 16]` | `[B, 4, 16]`    | Literal `1` broadcasts to symbolic `B`     |
| `[2, 1, 4, 8]` | `[3, 8, 16]` | `[2, 3, 4, 16]` | Multi-axis right-aligned broadcast         |
| `[A, 4, 8]`    | `[B, 8, 16]` | _Error_         | Symbols `A`, `B` cannot broadcast          |
| `[]`           | `[8, 16]`    | _Error_         | `ScalarInput` (rank-0 rejected)            |

#### Mixed Precision & Explicit Result DType

`MatmulOp::new(ctx, lhs, rhs, result_dtype)` allows operands to have different dtypes and requires
the caller to specify `result_dtype` explicitly (e.g., `bf16 @ bf16 -> f32`, `f16 @ f16 -> f16`,
`f8E4M3FN @ f8E4M3FN -> bf16`). Operand and result devices must still match via
`SingleDeviceInterface`.

### 4.3 `mkg.relu`

Defined in [`ops/elementwise/unary.rs`](../src/ops/elementwise/unary.rs). Elementwise rectified linear unit:
$\text{relu}(x) = \max(x, 0)$.

```text
%res = mkg.relu (%x) : <tensor_ty>
```

Because the operand and result types are guaranteed identical (same shape, dtype, and device), the
type is printed **once** (`format = "\`(\` $0 \`) : \` type($0)"`).

Interfaces: `OneOpdInterface`, `OneResultInterface`, `SingleDeviceInterface`, `SameOperandsType`,
`SameResultsType`, `SameOperandsAndResultType`, `SideEffects(false)`.

**Interface-only verification (`verifier = "succ"`):** `ReluOp` deliberately has no custom `Verify`
body. Its operand/result type constraints (`TensorType`) plus its interface list enforce every
invariant (1 tensor operand, 1 tensor result, identical type, single device). Any shape (including
rank-0 and symbolic) and any dtype are accepted.

### 4.4 Normalization and Gated-MLP Ops

These are what a pre-norm SwiGLU block needs (`RMSNorm → gate/up → SiLU · mul → down → residual`).

| Op | Meaning |
| --- | --- |
| `mkg.silu (x)`, `mkg.rsqrt (x)` | Elementwise `x · sigmoid(x)` and `1 / sqrt(x)` |
| `mkg.add (a, b)`, `mkg.mul (a, b)` | Elementwise on two tensors of the **same type** |
| `mkg.cast (x)` | Changes the dtype, nothing else |
| `mkg.const <v>` | Rank-0 constant |
| `mkg.broadcast (x) dims [..]` | Dimension `i` of `x` becomes dimension `dims[i]` of the result; `x` is repeated along the others |
| `mkg.reduce <add> (x) dims [..]` | Combines the elements along `dims` with `add` and drops those dimensions |

- **Broadcasting is an op, not a rule of `add` and `mul`.** A scale per row and a gain per column of a
  `[B, 2048]` tensor differ only in `dims`, and both rewrites in
  [`AlgebraicRewrites.md`](AlgebraicRewrites.md) turn on that difference. It costs nothing at runtime:
  lowering folds every broadcast into an access map.
- **`silu` stays one op.** Split into `sigmoid` and `mul`, it would be two roundings in `bf16`.
- **`reduce` drops its dimensions**, so there is one way to write a norm, not one with and one
  without a trailing `1`.
- **The combiner of a `reduce` is an attribute.** Shape rules, lowering and fusion are the same for every
  combiner, so they are written once, on one op. Only three things depend on it: the value an
  accumulator starts from, the rewrites that may move an op past the reduction, and the emitted code.
  `mkf.reduce` and `mkt.tile_reduce` carry the same attribute. `argmax` will be its own op, because it
  returns an index and not a combined element.

### 4.5 Planned Op Surface

`mkg` grows strictly on demand:

- **Planned:** `reduce<max>` and the ops attention needs.
- **Future (dynamic routing / MoE):**
  - Quarantined dynamic routing / gather-scatter region ops whose boundary preserves static shapes
    outside the dynamic expert-dispatch region.

---

## 5. Concrete IR Examples

### 5.1 Two-Layer MLP (`relu(x @ w1) @ w2`)

This is the exact canonical IR produced and round-trip tested in
[`tests/format.rs`](../tests/format.rs):

```text
mkg.graph @mlp: builtin.function <(mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>)> {
  ^entry(v0: mkg.tensor <[B, 4096], f16, gpu:0>, v1: mkg.tensor <[4096, 4096], f16, gpu:0>, v2: mkg.tensor <[4096, 4096], f16, gpu:0>):
    v3 = mkg.matmul (v0, v1) : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>)
    v4 = mkg.relu (v3) : mkg.tensor <[B, 4096], f16, gpu:0>
    v5 = mkg.matmul (v4, v2) : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>)
    mkg.output (v5)
}
```

Key observations:

- `B` is bound by `v0`, so `v3`, `v4`, `v5`, and the graph result are all valid without introducing
  any unbound symbols.
- `v3` and `v4` have the same type; `mkg.relu` prints it once.
- When lowered to `mkf`, `v3` and `v4` fuse into a single `mkf.kernel` (`v3` becomes a virtual
  tensor), while `v4 → v5` remains an `mkg.tensor` edge between two `mkf.kernel` ops inside the
  exact same `mkg.graph @mlp`.

### 5.2 Batched Mixed-Precision MatMul + Vector Projection

```text
mkg.graph @batched_proj: builtin.function <(mkg.tensor <[B, 1, 128, K], bf16, gpu:0>, mkg.tensor <[4, K, 64], bf16, gpu:0>, mkg.tensor <[64], f32, gpu:0>) -> (mkg.tensor <[B, 4, 128], f32, gpu:0>)> {
  ^entry(x: mkg.tensor <[B, 1, 128, K], bf16, gpu:0>, w: mkg.tensor <[4, K, 64], bf16, gpu:0>, p: mkg.tensor <[64], f32, gpu:0>):
    // Literal `1` broadcasts to `4`; leading `B` broadcasts from right-aligned `[4, K, 64]`;
    // explicit `f32` accumulation/result dtype chosen on bf16 inputs.
    h = mkg.matmul (x, w) : (mkg.tensor <[B, 1, 128, K], bf16, gpu:0>, mkg.tensor <[4, K, 64], bf16, gpu:0>) -> (mkg.tensor <[B, 4, 128, 64], f32, gpu:0>)
    // Rank-1 RHS `[64]` acts as `[64, 1]` and squeezes the trailing `1`.
    y = mkg.matmul (h, p) : (mkg.tensor <[B, 4, 128, 64], f32, gpu:0>, mkg.tensor <[64], f32, gpu:0>) -> (mkg.tensor <[B, 4, 128], f32, gpu:0>)
    mkg.output (y)
}
```

### 5.3 Algebraic Rewrites at `mkg` Level

Because `mkg` represents pure whole-tensor math before fusion or tiling, algebraic transformations
that depend on mathematical properties (such as bilinearity of `matmul`) live cleanly as explicit
`mkg → mkg` passes—see [`AlgebraicRewrites.md`](AlgebraicRewrites.md) for the full
`RMSNorm → MatMul` commutation example (`((x * inv_rms) * gamma) @ W  ==>  ((x * gamma) @ W) * inv_rms`).

---

## 6. Verifier Specification

Every construct in `mkg` is self-verifying: **anything built by the Rust builders (`::new`) is
guaranteed to pass `.verify(ctx)`**, and **any raw or parsed IR is checked exhaustively** by the
verifiers below.

| Construct               | Verification Rules                                                                                                                                                                                                                                                                                                                                | Error Type / Mechanism                                                                                                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mkg.tensor`            | All `Dim::Static(d)` satisfy `d >= 0`; product of static dims does not overflow `i64`.                                                                                                                                                                                                                                                            | `TensorType::verify`                                                                                                                                                                               |
| `SingleDeviceInterface` | All `mkg.tensor` operands and results of an op share one `Device`.                                                                                                                                                                                                                                                                                | `SingleDeviceInterface::verify`                                                                                                                                                                    |
| `mkg.graph`             | Signature is `builtin.function`; all signature inputs & results are `mkg.tensor`; `^entry` block args match signature inputs; body ends in `mkg.output` whose operand types match signature results; no nested op uses a value defined outside the graph; every `Dim::Symbolic` on any nested op's `mkg.tensor` result is bound by a graph input. | `GraphVerifyErr` (`SignatureNotFunction`, `NonTensorInput`, `NonTensorResult`, `EntryArgsMismatch`, `MissingOutput`, `OutputAlreadySet`, `OutputTypesMismatch`, `UnboundSymbol`, `UsesOuterValue`) |
| `mkg.output`            | Immediate parent op is `mkg.graph`; 0 results; is block terminator.                                                                                                                                                                                                                                                                               | `GraphVerifyErr::OutputOutsideGraph`, `IsTerminatorInterface`, `NResultsInterface<0>`                                                                                                              |
| `mkg.matmul`            | 2 `mkg.tensor` operands, 1 `mkg.tensor` result, same device; both ranks $\ge 1$; contracted dims provably equal; batch dims provably equal or literal `1`; result shape equals inferred shape.                                                                                                                                                    | `ShapeError` (`ScalarInput`, `InnerDimMismatch`, `BatchDimMismatch`), `SingleDeviceInterface`, `MatmulOp::verify`                                                                                  |
| `mkg.relu`              | 1 `mkg.tensor` operand, 1 `mkg.tensor` result, identical type (shape, dtype, device).                                                                                                                                                                                                                                                             | Interface-only (`verifier = "succ"`): `OneOpdInterface`, `OneResultInterface`, `SingleDeviceInterface`, `SameOperandsType`, `SameResultsType`, `SameOperandsAndResultType`                         |

---

## 7. Design Decisions & Rejected Alternatives

### ADR 1: Always-Ranked Symbolic Dimensions with No Guessing

- **Decision:** Every `mkg.tensor` has a fixed rank (`Vec<Dim>`) where each dimension is either a
  concrete integer `Static(i64)` or a named symbol `Symbolic(Identifier)`. Contraction and
  broadcasting never speculate about symbolic equality or whether a symbol equals `1`.
- **Context & Prior Art:** PyTorch FX / TorchDynamo and MLIR's `tensor<?x4096xf16>` use anonymous
  unknown dimensions (`?`) or runtime guards (SymPy expressions + specialization guards). StableHLO
  and TOSA allow dynamic `?` dims that defer compatibility checks to runtime or require separate
  shape-dialect (`shape.assuming`) witnesses. Modular MAX Graph uses named symbolic dims (`Dim("B")`).
- **Why:** Obelisk targets persistent GPU megakernels where runtime shape checks inside kernels are
  forbidden (host checks once at launch). Named symbols let the compiler prove statically that
  `[B, 4096]` and `[B, 4096]` match across an entire transformer layer—enabling static fusion in
  `mkf` and static tile-count / event-family indexing in `mks`/`mkt`—without carrying a symbolic
  algebra solver or runtime guard machinery.
- **Rejected alternative:** Anonymous `?` dimensions or unranked `tensor<*xf16>`, which force
  either conservative fusion refusals or runtime guard injection inside generated kernels.

### ADR 2: Explicit `Device` in `mkg.tensor` + `SingleDeviceInterface`

- **Decision:** `Device` (`cpu:N` / `gpu:N`) is part of `mkg.tensor`'s type, and compute ops
  implement `SingleDeviceInterface`.
- **Why:** Making placement part of the type makes device mismatches a compile-time type error
  before any lowering runs, prevents accidental cross-device fusion in `mkf` (`mkf.kernel` also
  implements `SingleDeviceInterface`), and prepares cleanly for future multi-GPU graphs where
  explicit collective / transfer ops (`mkg.all_reduce`, `mkg.transfer`) bridge devices.
- **Rejected alternative:** Leaving `mkg` device-agnostic and attaching placement as a side-table
  attribute late in compilation, which silently allows illegal cross-device fusions and complicates
  multi-device graph verification.

### ADR 3: Ordinary SSA Block (Not an MLIR Graph Region)

- **Decision:** `mkg.graph`'s body is a single standard SSA basic block (`^entry`) with dominance
  ordering—values must be defined before use.
- **Why:** MLIR "graph regions" (like `tf_executor.graph` or `hw.module`) allow cycles and
  arbitrary def-use order, forcing every analysis pass to topologically sort or guard against
  cycles. Neural network forward passes are acyclic DAGs; an ordinary SSA block gives every pass
  in `mkg`, `mkf`, and `mks` a verified topological order for free.

### ADR 4: Reusing `mkg.graph` and `mkg.tensor` Across `mkf` and `mks`

- **Decision:** Neither `mkf` nor `mks` defines its own graph container or HBM tensor type;
  `mkf.kernel` ops sit directly inside `mkg.graph` and exchange `mkg.tensor` values.
- **Why:** Eliminates duplicate container boilerplate and verification (`IsolatedFromAbove`,
  `UnboundSymbol`, signature checking), and allows incremental lowering where `mkg` ops and
  `mkf.kernel` ops coexist in the same `mkg.graph` during `mkg → mkf`.
- **Rejected alternative:** Separate `mkf.module` / `mkf.tensor` and `mks.module` / `mks.tensor`
  wrapper types, which duplicate symbol-binding checks and force all-or-nothing dialect conversion.

### ADR 5: Explicit `mkg` Algebraic Rewrites Instead of Hidden Fusion Rewrites

- **Decision:** Mathematical transformations that alter operation order or floating-point
  reassociation (like commuting RMSNorm's `inv_rms` past `matmul`) are explicit `mkg → mkg`
  rewrites (documented in [`AlgebraicRewrites.md`](AlgebraicRewrites.md)), while `mkf` performs
  strictly semantics-preserving structural fusion.
- **Why:** Keeps numerical/precision tradeoffs auditable and opt-in at the graph level, while keeping
  `mkf`'s structural fusion rules (`SF1–SF3`) purely structural, deterministic, and easy to verify. (Unlike
  TASO/Mirage superoptimizers, Obelisk does not search exponential rewrite spaces blindly.)

### ADR 6: Explicit `result_dtype` on `mkg.matmul`

- **Decision:** `MatmulOp::new` takes `result_dtype: DType` explicitly rather than forcing
  `res.dtype == lhs.dtype == rhs.dtype`.
- **Why:** Modern GPU tensor cores routinely compute mixed-precision GEMMs (`f16 @ f16 -> f32`,
  `bf16 @ bf16 -> f32`, `f8E4M3FN @ f8E4M3FN -> bf16`). Encoding the output dtype directly on
  `mkg.matmul` avoids mandatory `matmul + cast` pairs that would otherwise obscure precision
  intent or materialize extra casts.

### ADR 7: Pliron Self-Registration Caveat

- **Implementation note** (see [`lib.rs`](../src/lib.rs)): Pliron ops and types self-register into
  every `Context::new()` via link-time constructors (`linkme`). Any binary or test that only parses
  `mkg` textual IR without referencing a Rust symbol from `dialect-mkg` must include
  `use dialect_mkg as _;` so the linker does not strip the crate's registration entries (otherwise
  parsing fails with `Unregistered dialect mkg`).
