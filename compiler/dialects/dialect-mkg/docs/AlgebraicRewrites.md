# Algebraic Rewrites (`mkg`)

This document specifies **explicit, toggleable algebraic rewrites** on `mkg.graph` before lowering
to `mkf.kernel`.

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). Downstream structural fusion
lives in [`dialect-mkf/docs/FusionRules.md`](../../dialect-mkf/docs/FusionRules.md), and Task phase
derivation lives in [`dialect-mks/docs/PhaseDerivation.md`](../../dialect-mks/docs/PhaseDerivation.md).

Status: implemented in [`passes/`](../src/passes/mod.rs) for the cases listed under each rule.

| Rule | Rewrite | Pass | Default |
| ---- | ------- | ---- | ------- |
| AR1 | `(x * s) @ W` → `(x @ W) * s` for a scale `s` with one value per row | `hoist_scales` | on; `f16` needs `allow_f16_scale_hoist` |
| AR2 | `(x * g) @ W` → `x @ (g * W)` for parameters `g` and `W` | `fold_weight_scales` | on |

`rewrite_graph` runs AR1 before AR2, because hoisting `inv_rms` is what puts `x * gamma` directly in
front of the matmul. `split_init` (section 4) then moves `g * W` out of the graph that runs on every
call.

---

## 1. Why these rewrites live in `mkg`

Some optimisations rely on identities that hold for real numbers but change rounding or the range of
intermediate values. Pulling `inv_rms` past a matmul, so that both run in one pass over the data, is one.
By Criterion 2 of [`CLAUDE.md`](../../../../CLAUDE.md), fusion in `mkf` and scheduling in `mks` may only
reassociate reductions and must never do this silently. So these rewrites are passes on `mkg.graph`, each
with a switch, and the graph before and after can be compared.

They look for a structure, such as a factor that does not vary along the reduced dimension, and not for a
named pattern such as "RMSNorm followed by a matmul".

---

## 2. Rule AR1: Hoist Reduction-Invariant Scale Past Linear Ops

### Mathematical basis

Scalar multiplication distributes over any linear contraction or additive reduction whenever the
scale $s$ **does not vary along the contracted/reduced dimension $k$**:

$$\sum_k \big(s \cdot f(k)\big) \;=\; s \cdot \sum_k f(k) \qquad \text{whenever } s \text{ is broadcast-invariant along } k$$

When $s$ is itself produced by an earlier reduction over $k$ (such as `inv_rms[m]` from
`sum_k(x^2)`), multiplying `x * s` before the second reduction creates a sequential dependency chain
across $k$ (reduction depth 2 in `mks`, which means 2 passes over $k$). Hoisting $s$ past the linear op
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
[`derive_phases`](../../dialect-mks/src/analysis/phases.rs) derives **1 pass** over
`d2`, with `inv_rms` and the final multiply in the epilogue. Neither needs a special case.

### Pattern & preconditions

**Implemented:** the left operand of `mkg.matmul` or `mkg.vecmat`, where the scale is `mkg.broadcast` repeated along
the last dimension. The scale may pass float casts and other multiplications on its way to the
matmul, and broadcasts that keep `K` last, such as one copy of a row per expert. The other forms below are not
implemented.

In general the rule applies to any linear consumer $L$ contracting/reducing dimension $K$:

- **LHS of `mkg.matmul`:** `matmul(mul(a, s), b)` → `mul(matmul(a, b), s')`
- **RHS of `mkg.matmul`:** `matmul(a, mul(b, s))` → `mul(matmul(a, b), s')`
- **Additive reduction:** `reduce<add>(mul(a, s), dim=K)` → `mul(reduce<add>(a, dim=K), s')`

(`mul` is commutative, so `mul(s, a)` matches too, and `s'` has the broadcast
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
4. **Profitable:** the other factor is not itself the result of a matmul. A scale on a matmul's result
   already runs once per output element, after the sum. Hoisting it past the next matmul as well would
   gain nothing, and `inv_rms` would have to cross into that kernel through HBM. In a SwiGLU block this
   is what stops the scale at the gate and up projections instead of carrying it past the down
   projection.
5. **Explicitly enabled:** controlled by a pass flag in the `mkg` rewrite pipeline (Criterion 2).

### Example: `RMSNorm → MatMul`

Types are shortened to shape and dtype. [`testdata/swiglu.mkg`](../testdata/swiglu.mkg) is a complete graph
that parses.

**Before AR1**, two passes over `K`:

```text
// x: [B, 4096] bf16, gamma: [4096] bf16, w: [4096, 4096] bf16
xf  = mkg.cast (x)                          // [B, 4096] f32
sq  = mkg.mul (xf, xf)                      // [B, 4096] f32
ss  = mkg.reduce <add> (sq) dims [1]        // [B] f32
inv = ...                                   // [B] f32, rsqrt (ss / 4096 + eps)
s   = mkg.broadcast (inv) dims [0]          // [B, 4096] f32, the same along K
xn  = mkg.mul (xf, s)                       // [B, 4096] f32
xb  = mkg.cast (xn)                         // [B, 4096] bf16
g   = mkg.broadcast (gamma) dims [1]        // [B, 4096] bf16, varies along K
xg  = mkg.mul (xb, g)                       // [B, 4096] bf16
y   = mkg.matmul (xg, w)                    // [B, 4096] bf16
```

**After AR1**, one pass over `K`. The ops up to `inv` stay as they are:

```text
xg  = mkg.mul (x, g)                        // [B, 4096] bf16, does not need inv
acc = mkg.matmul (xg, w)                    // [B, 4096] f32
s   = mkg.broadcast (inv) dims [0]          // [B, 4096] f32, now along N
sc  = mkg.mul (acc, s)                      // [B, 4096] f32, once per output element
y   = mkg.cast (sc)                         // [B, 4096] bf16
```

The casts of `x` to `f32` and back cancel, so `x` enters `xg` as it was stored. `x * inv` is no longer
rounded to `bf16`, which is the change in rounding that makes this rewrite a choice.

---

## 3. Generality: Beyond `RMSNorm → MatMul`

Because Rule AR1 checks **algebraic structure** (broadcast-invariant scale feeding a linear
contraction/reduction) rather than op names, the exact same rule covers multiple core ML patterns:

| Pattern                                                         | Invariant scale `s`                  | Linear op `L`          | Effect                                                               |
| --------------------------------------------------------------- | ------------------------------------ | ---------------------- | -------------------------------------------------------------------- |
| **`RMSNorm → MatMul`**                                          | `inv_rms[B, 1]`                      | `matmul(_, W)`         | Collapses 2 passes → 1 pass; eliminates `X_norm` HBM traffic         |
| **Per-row / per-column quantized `MatMul`** (FP8 / INT8 / INT4) | `scale_x[B, 1]`, `scale_w[1, N]`     | `matmul(X_q, W_q)`     | Tensor Cores run raw quantized MMA; scales hoist into epilogue       |
| **Attention `Softmax → P @ V`**                                 | `1 / sum_k(exp(S))` (`[B, H, Q, 1]`) | `matmul(P, V)`         | Hoists Softmax denominator past `P @ V` (one half of FlashAttention) |
| **Scaled `reduce<add>` / `Conv`**                               | Any `s` invariant along reduced dim  | `reduce<add>` / `conv` | Moves broadcast multiply out of the inner reduction loop             |

### Natural future extensions (noted for completeness)

- **Positively homogeneous ops (`s > 0`):** when `s` is provably positive (e.g. `rsqrt(...)` or
  `exp(...)`), `s` also commutes past `relu` (`relu(s * x) = s * relu(x)`) and `reduce<max>`.
- **Affine shifts (`LayerNorm → MatMul`):** linearity over subtraction gives
  $\sum_k r_m (X_{m,k} - \mu_m) \gamma_k W_{k,n} = r_m (\sum_k X_{m,k} \gamma_k W_{k,n} - \mu_m \sum_k \gamma_k W_{k,n})$.

### Where AR1 must **not** apply

- **Non-homogeneous nonlinearities** between `mul(x, s)` and `matmul`: `SiLU`, `GELU`, `Tanh`,
  `Sigmoid`, `exp` ($\text{SiLU}(s \cdot x) \neq s \cdot \text{SiLU}(x)$).
- **Scales varying along $K$:** `gamma[K]` or group-wise quantization scales `scale[B, K / 128]`
  cannot hoist past a full-$K$ contraction.

---

## 4. Rule AR2: Fold a Gain into the Weight

$$\sum_k (x_{m,k} \, g_k) \, W_{k,n} \;=\; \sum_k x_{m,k} \, (g_k \, W_{k,n})$$

AR1 cannot move `gamma`: it varies along `K`. But `gamma` and `W` are both parameters, so `gamma * W`
can be computed once. The matmul then reads `x` from shared memory exactly as it was loaded. Without
the rewrite, every stream step would multiply the page by `gamma` and write it back before the tensor
cores could start.

**Preconditions:** `g` is a rank-1 parameter broadcast along `K`, `W` is a parameter of the same dtype,
and `x * g` feeds the left operand. So a gain in front of 4-bit weights (`mxfp4`) stays where it is: 32 rows
of `W` share a scale there and cannot take a factor each. The rounding moves from `x * g` to `g * W`.

### The init graph (`split_init`)

`split_init` moves every op that depends only on parameters into a second graph, `@<name>_init`. Its
results become inputs of the main graph, and parameters the main graph no longer reads are dropped:

```text
@mlp      (x, g, W) { W' = mul (W, broadcast g); y = matmul (x, W') }
// becomes
@mlp_init (g, W)    { W' = mul (W, broadcast g); output W' }
@mlp      (x, W')   { y = matmul (x, W') }
```

This only moves computation, so it is exact. `mkgen` emits the init graph as a host function that runs
once after the weights load. It has a host form for elementwise ops only; an init graph with, say, a
product of two parameters is rejected at emission.

### With a rewrite turned off

The graph still lowers, fuses and schedules, so the kernels can be compared at those stages. For
`RMSNorm → MatMul`, warp specialization then rejects it: without AR1 the norm is a kernel without a
matmul, and without AR2 the matmul reads a computed operand instead of a loaded page. `mkt` supports
neither yet.

---

## 5. Prior Art

- **TASO / Mirage (superoptimization & equality saturation):** discover scale hoisting and
  reduction commutation algebraically over tensor expressions; Obelisk keeps the same algebraic
  formulation as a deterministic, inspectable `mkg` pass with explicit FP guardrails (Criterion 2).
- **FlashAttention / CUTLASS epilogue scaling:** use the same `K`-invariant scale hoisting for
  Softmax denominators and per-token/per-channel quantization scales.
