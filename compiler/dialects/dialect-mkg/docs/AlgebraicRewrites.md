# Algebraic Rewrites (`mkg`)

This document specifies **explicit, toggleable algebraic rewrites** on `mkg.graph` before lowering
to `mkf.kernel`.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). Downstream structural fusion
lives in [`dialect-mkf/docs/FusionRules.md`](../../dialect-mkf/docs/FusionRules.md), and Task phase
derivation lives in [`dialect-mks/docs/PhaseDerivation.md`](../../dialect-mks/docs/PhaseDerivation.md).

Status: design spec for Hero 2 (`RMSNorm → MatMul`).

---

## 1. Why Algebraic Rewrites Live in `mkg` (and Stay Toggleable)

By **Criterion 2 (semantics separate from schedule)**, `mkf` fusion and `mks` scheduling may only
reassociate floating-point reductions—they must **never** silently change the algebra of a program.

Some high-impact GPU optimizations rely on identities that are exact over $\mathbb{R}$ but change
floating-point rounding or intermediate dynamic range (for example, pulling `inv_rms` past `MatMul`
so `RMSNorm → MatMul` runs in 1 pass instead of 2). Keeping those rewrites in `dialect-mkg` as
**explicit, opt-in passes**:

1. Keeps `mkf` structural fusion (`SF1–SF3`) 100% semantics-preserving.
2. Makes numerical tradeoffs visible, verifiable, and toggleable per model or dtype (`bf16` vs. `f16`).
3. Matches structural op properties (linearity, broadcast invariance) rather than brittle hardcoded
   pattern names like `"RMSNormMatMul"`.

---

## 2. Rule AR1: Hoist Reduction-Invariant Scale Past Linear Ops

### Mathematical basis

Scalar multiplication distributes over any linear contraction or additive reduction whenever the
scale $s$ **does not vary along the contracted/reduced dimension $k$**:

$$\sum_k \big(s \cdot f(k)\big) \;=\; s \cdot \sum_k f(k) \qquad \text{whenever } s \text{ is broadcast-invariant along } k$$

When $s$ is itself produced by an earlier reduction over $k$ (such as `inv_rms[m]` from
`sum_k(x^2)`), multiplying `x * s` before the second reduction creates a sequential dependency chain
across $k$ (`r_depth = 2` in `mks`, forcing 2 passes over $k$). Hoisting $s$ past the linear op
breaks that dependency:

```text
Before (r_depth = 2 => 2 passes over K):
  x ──► ss (reduces K) ──► inv_rms ──► mul(x, inv_rms) ──► matmul (reduces K)

After (r_depth = 1 => 1 pass over K + epilogue scale):
  x ──► ss (reduces K, r_depth = 1) ──► inv_rms ──────────────┐
                                                              ├──► mul(acc, inv_rms)
  x ──► mul(x, gamma) ──► matmul (reduces K, r_depth = 1) ────┘
```

With both `K`-reductions independent, `mkf` `SF2` + `SF3` fuse them into a single kernel, and `mks`
[`derive_phases`](../../dialect-mks/src/analysis/phases.rs) automatically derives **1 pass** over
`d2` with `inv_rms` and the final multiply in the epilogue—no special-case logic in `mkf` or `mks`.

### Pattern & preconditions

Applies to any linear consumer $L$ contracting/reducing dimension $K$:

- **LHS of `mkg.matmul`:** `matmul(mul(a, s), b)` → `mul(matmul(a, b), s')`
- **RHS of `mkg.matmul`:** `matmul(a, mul(b, s))` → `mul(matmul(a, b), s')`
- **Additive reduction:** `reduce<add>(mul(a, s), dim=K)` → `mul(reduce<add>(a, dim=K), s')`

(where `mul` is commutative, so `mul(s, a)` matches identically, and `s'` has the broadcast
dimension corresponding to $K$ dropped or matched to the output shape of $L$).

**Preconditions (all must hold):**

1. **Invariant along $K$:** in the broadcasted shape of `mul(a, s)`, `s`'s dimension aligned with
   the contracted/reduced dimension $K$ is either **absent** (rank-broadcast) or statically **`1`**.
   - Example that **passes:** `a: [B, K]`, `s: [B, 1]` (or `[B]` with explicit broadcast) → `s` has
     size `1` along `K`.
   - Example that **fails:** `a: [B, K]`, `gamma: [K]` → `gamma` varies along `K`, so it stays
     inside `matmul`.
2. **Accumulation / dtype safety:**
   - The linear op $L$ accumulates in wide precision (e.g. `f32`) and the hoisted `mul` runs in
     that wide precision _before_ any narrowing `cast` to `bf16`/`f16` (preserving accuracy).
   - **Dynamic-range guardrail:** enabled by default when the input element type has `f32`-range
     exponent (`bf16`, `f32`). For `f16` (max ~`65504`), unscaled activations can overflow before
     dividing by RMS, so hoisting requires an explicit opt-in flag (`allow_f16_scale_hoist`).
3. **No harmful extra materialization:** `mul(a, s)` has a single user (or all of its users are
   eligible linear ops), so hoisting actually eliminates `mul(a, s)` rather than keeping it alive.
4. **Explicitly enabled:** controlled by a pass flag in the `mkg` rewrite pipeline (Criterion 2).

### Concrete `mkg` IR example: Hero 2 (`RMSNorm → MatMul`)

**Before AR1** (uncommuted; lowers to 2 passes over `K`):

```text
// x: [B, 4096] bf16, gamma: [4096] bf16, w: [4096, 4096] bf16
xf      = mkg.cast (x)                         : [B, 4096] f32
sq      = mkg.mul (xf, xf)                     : [B, 4096] f32
ss      = mkg.reduce<add> (sq) dim = 1         : [B, 1] f32
inv_rms = mkg.rsqrt (ss * (1/4096) + 1e-5)     : [B, 1] f32       // size 1 along K!

x_norm  = mkg.mul (xf, inv_rms)                : [B, 4096] f32
x_bf16  = mkg.cast (x_norm)                    : [B, 4096] bf16
xg      = mkg.mul (x_bf16, gamma)              : [B, 4096] bf16   // gamma varies along K
acc     = mkg.matmul (xg, w)                   : [B, 4096] f32
y       = mkg.cast (acc)                       : [B, 4096] bf16
```

**After AR1** (`inv_rms` hoisted past `mul(_, gamma)` and `matmul`; lowers to 1 pass over `K`):

```text
xf      = mkg.cast (x)                         : [B, 4096] f32
sq      = mkg.mul (xf, xf)                     : [B, 4096] f32
ss      = mkg.reduce<add> (sq) dim = 1         : [B, 1] f32
inv_rms = mkg.rsqrt (ss * (1/4096) + 1e-5)     : [B, 1] f32

xg      = mkg.mul (x, gamma)                   : [B, 4096] bf16   // independent of inv_rms!
acc     = mkg.matmul (xg, w)                   : [B, 4096] f32    // r_depth = 1
sc      = mkg.mul (acc, inv_rms)               : [B, 4096] f32    // runs in epilogue!
y       = mkg.cast (sc)                        : [B, 4096] bf16
```

_(Note the narrowing cast `x_bf16 = cast(x_norm)` in the uncommuted IR: because `inv_rms` is hoisted
out to `f32` after `matmul`, `x` enters `xg = mul(x, gamma)` directly in `bf16`—avoiding a
round-trip cast and keeping both `bf16` Tensor Core inputs intact. That change in intermediate
rounding is exactly why this rewrite is explicit and toggleable in `mkg`.)_

---

## 3. Generality: Beyond `RMSNorm → MatMul`

Because Rule AR1 checks **algebraic structure** (broadcast-invariant scale feeding a linear
contraction/reduction) rather than op names, the exact same rule covers multiple core ML patterns:

| Pattern                                                         | Invariant scale `s`                  | Linear op `L`          | Effect                                                               |
| --------------------------------------------------------------- | ------------------------------------ | ---------------------- | -------------------------------------------------------------------- |
| **`RMSNorm → MatMul`** (Hero 2)                                 | `inv_rms[B, 1]`                      | `matmul(_, W)`         | Collapses 2 passes → 1 pass; eliminates `X_norm` HBM traffic         |
| **Per-row / per-column quantized `MatMul`** (FP8 / INT8 / INT4) | `scale_x[B, 1]`, `scale_w[1, N]`     | `matmul(X_q, W_q)`     | Tensor Cores run raw quantized MMA; scales hoist into epilogue       |
| **Attention `Softmax → P @ V`**                                 | `1 / sum_k(exp(S))` (`[B, H, Q, 1]`) | `matmul(P, V)`         | Hoists Softmax denominator past `P @ V` (one half of FlashAttention) |
| **Scaled `reduce<add>` / `Conv`**                               | Any `s` invariant along reduced dim  | `reduce<add>` / `conv` | Moves broadcast multiply out of the inner reduction loop             |

### Natural future extensions (not needed before Hero 2, noted for completeness)

- **Positively homogeneous ops (`s > 0`):** when `s` is provably positive (e.g. `rsqrt(...)` or
  `exp(...)`), `s` also commutes past `relu` (`relu(s * x) = s * relu(x)`) and `reduce<max>`.
- **Affine shifts (`LayerNorm → MatMul`):** linearity over subtraction gives
  $\sum_k r_m (X_{m,k} - \mu_m) \gamma_k W_{k,n} = r_m (\sum_k X_{m,k} \gamma_k W_{k,n} - \mu_m \sum_k \gamma_k W_{k,n})$.
- **Offline inference weight folding:** when `W` and `gamma` are constant inference weights, folding
  `W'[k, n] = gamma[k] * W[k, n]` removes `x * gamma` from the `MatMul` mainloop entirely, keeping
  `X` in pure SMEM-to-MMA (`SS`) mode.

### Where AR1 must **not** apply

- **Non-homogeneous nonlinearities** between `mul(x, s)` and `matmul`: `SiLU`, `GELU`, `Tanh`,
  `Sigmoid`, `exp` ($\text{SiLU}(s \cdot x) \neq s \cdot \text{SiLU}(x)$).
- **Scales varying along $K$:** `gamma[K]` or group-wise quantization scales `scale[B, K / 128]`
  cannot hoist past a full-$K$ contraction.

---

## 4. Prior Art

- **TASO / Mirage (superoptimization & equality saturation):** discover scale hoisting and
  reduction commutation algebraically over tensor expressions; Obelisk keeps the same algebraic
  formulation as a deterministic, inspectable `mkg` pass with explicit FP guardrails (Criterion 2).
- **FlashAttention / CUTLASS epilogue scaling:** use the same `K`-invariant scale hoisting for
  Softmax denominators and per-token/per-channel quantization scales.
