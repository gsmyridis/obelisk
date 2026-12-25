# Notes: Scale Hoisting, Fibers, and Rule AR1

## 0. Notation

| Symbol                    | Meaning                                                                                                |
| ------------------------- | ------------------------------------------------------------------------------------------------------ |
| $I$                       | index set kept by an operation (rows, batch, heads, …); may be a product such as $B \times H \times Q$ |
| $K$                       | index set summed over (contracted / reduced)                                                           |
| $J$                       | new output index set of an operation                                                                   |
| $\mathbb{R}^{I \times K}$ | tensors $a : I \times K \to \mathbb{R}$, with entries $a_{i,k}$                                        |
| $\odot$                   | elementwise (Hadamard) product                                                                         |
| $a_{i,\cdot}$             | the fiber of $a$ at $i$ (§2)                                                                           |

---

## 1. Reductions and contractions

### 1.1 Reduction

Let $\oplus$ be an associative, commutative operator with identity $e$ (a commutative monoid). The **reduction** of $a \in \mathbb{R}^{I \times K}$ along $K$ is

$$
r_i \;=\; \bigoplus_{k \in K} a_{i,k}, \qquad r \in \mathbb{R}^{I}
$$

The $K$ axis disappears, or is kept with size $1$.

| Reduction     | $\oplus$ | $e$       | Formula           | Linear?                    |
| ------------- | -------- | --------- | ----------------- | -------------------------- |
| `reduce<add>` | $+$      | $0$       | $\sum_k a_{i,k}$  | ✓                          |
| `reduce<max>` | $\max$   | $-\infty$ | $\max_k a_{i,k}$  | ✗ (positively homogeneous) |
| `reduce<mul>` | $\times$ | $1$       | $\prod_k a_{i,k}$ | ✗                          |

Example: the RMSNorm sum of squares, $ss_m = \sum_k x_{m,k}^2$.

### 1.2 Contraction

A **contraction** multiplies operands that share an index and sums over it:

$$
C_{i,j} \;=\; \sum_{k \in K} A_{i,k}\, B_{k,j}
$$

It is an elementwise product followed by a sum reduction:

$$
C = \operatorname{reduce}_{+,K}(P), \qquad P_{i,j,k} = A_{i,k}\,B_{k,j}
$$

| Operation      | Formula                  | Contracted          |
| -------------- | ------------------------ | ------------------- |
| Dot product    | $\sum_k u_k v_k$         | $k$                 |
| Matrix–vector  | $\sum_k A_{ik} v_k$      | $k$                 |
| Matmul         | $\sum_k A_{ik} B_{kj}$   | $k$                 |
| Batched matmul | $\sum_k A_{bik} B_{bkj}$ | $k$                 |
| Trace          | $\sum_k A_{kk}$          | both indices of $A$ |

In Einstein notation, a repeated index is summed implicitly: $C_{ij} = A_{ik} B_{kj}$, or `einsum("ik,kj->ij", A, B)`.

**Linearity.** A contraction is linear in each operand slot (bilinear for two operands: if the same scaled tensor feeds both slots, e.g. $XX^\top$, hoisting applies once per slot and pulls out $s^2$), and `reduce<add>` is linear. Rule AR1 depends on this.

---

## 2. Fibers

### 2.1 General definition

For a map $\pi : X \to Y$, the **fiber over** $y$ is $\pi^{-1}(y) = \{x \in X : \pi(x) = y\}$. The fibers split $X$ into disjoint pieces.

### 2.2 Fibers of a tensor

Take the projection on index sets $\pi : I \times K \to I$, $(i,k) \mapsto i$. Its fibers are $\pi^{-1}(i) = \{i\} \times K$. Let $\iota_i : K \to I \times K$, $k \mapsto (i,k)$ be the inclusion of the fiber.

The **fiber of $a$ at $i$** is $a$ restricted to that fiber:

$$
\rho_i(a) \;=\; a \circ \iota_i \;=\; a_{i,\cdot} \;=\; (a_{i,k})_{k \in K} \in \mathbb{R}^K
$$

$\rho_i : \mathbb{R}^{I \times K} \to \mathbb{R}^K$ is the **restriction map**, the pullback along $\iota_i$. It is linear and surjective.

The restrictions are **jointly injective**: two tensors are equal if and only if all their fibers are equal.

$$
a = a' \iff \rho_i(a) = \rho_i(a') \;\; \forall i \in I
$$

**Examples.**

- $A \in \mathbb{R}^{M \times K}$ with $I = M$: the fibers are the **rows** $A_{m,\cdot}$.
- $B \in \mathbb{R}^{K \times N}$ with $I = N$: the fibers are the **columns** $B_{\cdot,n}$.
- Attention scores $S_{b,h,q,k}$ with $I = B \times H \times Q$: each fiber holds one query's scores over all keys.

> In tensor-decomposition papers (Kolda & Bader), a _mode-$n$ fiber_ fixes every index except one. That matches this definition when $K$ is a single index.

---

## 3. Fiberwise maps

### 3.1 Definition

Let $\rho_i^{\text{in}} : \mathbb{R}^{I\times K} \to \mathbb{R}^K$ and $\rho_i^{\text{out}} : \mathbb{R}^{I\times J} \to \mathbb{R}^J$ be the restriction maps on input and output. A map $L : \mathbb{R}^{I \times K} \to \mathbb{R}^{I \times J}$ is **fiberwise over $I$** if there is a family $L_i : \mathbb{R}^K \to \mathbb{R}^J$ such that

$$
\rho_i^{\text{out}} \circ L \;=\; L_i \circ \rho_i^{\text{in}} \qquad \forall i \in I
$$

In other words, this square commutes for every $i$:

$$
\begin{array}{ccc}
\mathbb{R}^{I \times K} & \xrightarrow{\;\;L\;\;} & \mathbb{R}^{I \times J} \\[4pt]
\Big\downarrow{\scriptstyle \rho_i^{\text{in}}} & & \Big\downarrow{\scriptstyle \rho_i^{\text{out}}} \\[4pt]
\mathbb{R}^{K} & \xrightarrow{\;\;L_i\;\;} & \mathbb{R}^{J}
\end{array}
$$

Writing out the entries: $(La)_{i,\cdot} = L_i(a_{i,\cdot})$. Output fiber $i$ depends only on input fiber $i$.

### 3.2 Definition without choosing $L_i$

Because $\rho_i^{\text{in}}$ is surjective, the $L_i$ exist (and are unique) if and only if

$$
\rho_i^{\text{in}}(a) = \rho_i^{\text{in}}(a') \;\Longrightarrow\; \rho_i^{\text{out}}(La) = \rho_i^{\text{out}}(La')
$$

If $L$ is linear, this is a kernel inclusion:

$$
\ker \rho_i^{\text{in}} \;\subseteq\; \ker\big(\rho_i^{\text{out}} \circ L\big)
$$

That is, changing $a$ only outside fiber $i$ never changes output fiber $i$.

### 3.3 Equivalent views

- **Block-diagonal:** a linear fiberwise $L$, flattened to a matrix, is block-diagonal: $L = \bigoplus_{i \in I} L_i$.
- **Parallel:** the fibers can be computed independently, with no communication. This is why kernels map such indices to separate threadblocks.
- **Row-wise:** for a matrix with $I$ = rows, "fiberwise" is just "row-wise". The general term also covers column-wise, per-head, per-query and multi-index cases, and allows a different $L_i$ for each fiber.

### 3.4 Examples

| Map on $a \in \mathbb{R}^{M \times K}$              | Fiberwise over $m$? | Reason                                     |
| --------------------------------------------------- | ------------------- | ------------------------------------------ |
| $a \mapsto aW$                                      | ✓                   | row $m$ of output uses only row $m$ of $a$ |
| $a \mapsto \sum_k a_{m,k}$                          | ✓                   | each row reduced on its own                |
| $a \mapsto \gamma \odot a$, $\gamma$ indexed by $k$ | ✓                   | elementwise within each row                |
| $a \mapsto \operatorname{softmax}_k(a)$             | ✓ (not linear)      | normalizes within each row                 |
| $a \mapsto \sum_m a_{m,k}$                          | ✗                   | mixes rows                                 |
| $a \mapsto a^\top$                                  | ✗                   | moves entries between fibers               |
| $a \mapsto \operatorname{softmax}_m(a)$             | ✗                   | normalizes across rows                     |

### 3.5 Composition

**Lemma.** If $L$ is fiberwise with family $(L_i)$ and $M$ is fiberwise with family $(M_i)$, then $M \circ L$ is fiberwise with family $(M_i \circ L_i)$. If all the $L_i$ and $M_i$ are linear, so are the composites.

_Proof._ Stack the two squares: $\rho_i \circ M \circ L = M_i \circ \rho_i \circ L = M_i \circ L_i \circ \rho_i$. $\blacksquare$

---

## 4. Batching and broadcasting

### 4.1 Batch index (relative to an operand)

An index $i$ of operand $a$ is a **batch index for $L$** if $L$ is fiberwise over it: $i$ passes from input to output and different values never interact. For einsum-style operations:

| Index of operand $a$ | In output? | Role              |
| -------------------- | ---------- | ----------------- |
| batch                | yes        | kept, never mixed |
| contracted           | no         | summed away       |

Whether an index is batch depends on the operand. In $C_{mn} = \sum_k A_{mk} B_{kn}$, $m$ is batch for $A$ and $n$ is batch for $B$. The ML "batch dimension" is the special case where one index (say $b$) is batch for every operand, as in $C_{bmn} = \sum_k A_{bmk}B_{bkn}$.

### 4.2 Batching (vmap): applying a function along an index

Given $f : \mathbb{R}^K \to \mathbb{R}^J$,

$$
\operatorname{vmap} f : \mathbb{R}^{I \times K} \to \mathbb{R}^{I \times J}, \qquad \rho_i \circ \operatorname{vmap} f = f \circ \rho_i
$$

This is a fiberwise map in which every $L_i$ is the same $f$. Batching describes an **operation**.

### 4.3 Broadcasting: copying data along a missing index

$$
\beta_K : \mathbb{R}^{I} \to \mathbb{R}^{I \times K}, \qquad (\beta_K s)_{i,k} = s_i
$$

No computation happens: the values are repeated, and in memory the stride is 0. Broadcasting describes a **tensor**. Its fibers are constant: $\rho_i(\beta_K s) = s_i \mathbf{1}_K$.

### 4.4 How they fit together

In a batched operation, operands that have the batch index are batched, and operands that lack it are broadcast, so every fiber uses the same copy:

$$
C_{m,\cdot} = A_{m,\cdot}\,W \qquad (A \text{ batched over } m,\; W \text{ broadcast over } m)
$$

In JAX this is `vmap(f, in_axes=(0, None))(A, W)`, where `None` means "broadcast".

---

## 5. Rule AR1

### 5.1 Assumptions

**(L1) Fiberwise.** $L : \mathbb{R}^{I\times K} \to \mathbb{R}^{I \times J}$ is fiberwise over $I$, with family $(L_i)$.

**(L2) Homogeneous.** Each $L_i$ is linear. Only homogeneity is used:

$$
L_i(c\,x) = c\,L_i(x) \qquad \forall c \in \mathbb{R},\; x \in \mathbb{R}^K
$$

**(S) $K$-invariant scale.** $s \in \mathbb{R}^{I \times K}$ is constant on every fiber. Equivalently, $s$ is a broadcast:

$$
s_{i,k} = s_{i,k'} \;\; \forall k,k' \quad\iff\quad s = \beta_K(s') \text{ for some } s' \in \mathbb{R}^I
$$

> **Compiler pass preconditions (beyond the algebra):** in `mkg`, applying AR1 also requires that `mul(a, s)` has a single user (or all users are eligible linear ops, so hoisting actually eliminates it) and that $L$ accumulates in wide precision (`f32`) so the hoisted multiply runs before any narrowing cast.

### 5.2 Statement

$$
\boxed{\;L\big(\beta_K(s') \odot a\big) \;=\; \beta_J(s') \odot L(a)\;}
$$

A scale broadcast along the contracted axis can be moved past $L$, and afterwards it is broadcast along the output axis. The spec's $s'$ is exactly this: the un-broadcast scale, re-broadcast to $L$'s output shape.

### 5.3 Proof

By joint injectivity (§2.2), it is enough to compare fibers. For each $i$:

$$
\begin{aligned}
\rho_i\big(L(\beta_K(s') \odot a)\big)
&= L_i\big(\rho_i(\beta_K(s') \odot a)\big) && \text{(L1)}\\
&= L_i\big(s'_i\, \rho_i(a)\big) && \text{(S): fiber of the scale is } s'_i\mathbf{1}_K\\
&= s'_i\, L_i\big(\rho_i(a)\big) && \text{(L2)}\\
&= s'_i\, \rho_i(La) && \text{(L1)}\\
&= \rho_i\big(\beta_J(s') \odot La\big). && \blacksquare
\end{aligned}
$$

### 5.4 Instances

| Rewrite                          | $I$       | $K$ | $L_i(x)$                        |
| -------------------------------- | --------- | --- | ------------------------------- |
| `matmul(mul(a, s), W)`           | $m$       | $k$ | $x \mapsto xW$                  |
| `matmul(A, mul(b, t))`           | $n$       | $k$ | $x \mapsto Ax$                  |
| `reduce<add>(mul(a, s), K)`      | $i$       | $k$ | $x \mapsto \sum_k x_k$          |
| Softmax denominator past `P @ V` | $(b,h,q)$ | key | $x \mapsto x\,V_{b,h}$          |
| `RMSNorm → MatMul`: `matmul(mul(·, γ), W)` | $m$ | $k$ | $x \mapsto (\gamma \odot x)\,W$ |

**`RMSNorm → MatMul` written out**, with $r_m = \text{inv\_rms}_m$:

$$
y_{m,n} = \sum_k (r_m\, x_{m,k})\,\gamma_k\, W_{k,n} \;=\; r_m \sum_k x_{m,k}\,\gamma_k\, W_{k,n}
$$

### 5.5 Two different roles

- **The scale being hoisted** must satisfy (S): it is constant along $K$. $\gamma_k$ fails this, so $\gamma$ can't be hoisted.
- **The maps it is hoisted past** must satisfy (L1) and (L2): fiberwise and linear. They can vary along $K$ freely. Elementwise multiplication by $\gamma$ is a fiberwise linear map, so it becomes part of $L_i$.

By the composition lemma (§3.5), a chain of fiberwise linear maps is again fiberwise linear, so `inv_rms` moves past `mul(_, γ)` and `matmul` in one rewrite.

### 5.6 What breaks each assumption

| Fails          | Example                     | Why                                                                            |
| -------------- | --------------------------- | ------------------------------------------------------------------------------ |
| (S)            | $s = \gamma_k$              | the fiber $\gamma \odot a_{i,\cdot}$ is not a scalar multiple of $a_{i,\cdot}$ |
| (L2)           | SiLU, GELU, $\tanh$, $\exp$ | $\operatorname{SiLU}(c\,x) \ne c\operatorname{SiLU}(x)$                        |
| (L1)           | $(La)_k = \sum_i a_{i,k}$   | $\sum_i s_i a_{i,k}$: no single scale can be factored out                      |
| (S), groupwise | `scale[B, K/128]`           | constant only on sub-blocks of $K$, not on the whole fiber                     |

### 5.7 Relaxation: positive homogeneity

If $s' > 0$ is guaranteed (for example from `rsqrt` or `exp`), (L2) can be weakened to

$$
L_i(c\,x) = c\,L_i(x) \qquad \forall c > 0
$$

This adds $\operatorname{relu}$ and $\max_k$, which are positively homogeneous but not linear. (In IEEE 754 floating point, `exp` and `rsqrt` can underflow to `0.0`, so only $s' \ge 0$ is guaranteed; if $\pm\infty$ can appear, `0.0 * ±inf = NaN` must be guarded against.)

---

## 6. Hoisting

### 6.1 Compiler meaning

To **hoist** is to move an operation out of a place where it runs many times (an inner loop) to a place where it runs fewer times, without changing the result. The classic case is loop-invariant code motion:

```c
for (i = 0; i < n; i++) out[i] = a[i] * (x * y);   // before
float c = x * y;                                    // after: hoisted
for (i = 0; i < n; i++) out[i] = a[i] * c;
```

### 6.2 A reduction is a loop

$$
\underbrace{\sum_k (s_m A_{mk})\,B_{kn}}_{K \text{ multiplies by } s_m \text{, inside the loop}} \;\longrightarrow\; \underbrace{s_m \sum_k A_{mk} B_{kn}}_{\text{one multiply, after the loop}}
$$

(S) is the loop-invariance condition: $s$ must not change as $k$ changes.

### 6.3 Why it matters in `RMSNorm → MatMul`

- **Moved out of the mainloop:** in a 1-kernel tiled baseline where each $N$-tile scales $X$ inside the $K$-loop, hoisting cuts multiplies by $r$ from $B_m \cdot K$ per tile to $B_m \cdot B_n$ once in the epilogue ($K / B_n$ fewer per output element). Against a 2-kernel baseline (RMSNorm then MatMul), total multiplies by $r$ change from $B \cdot K$ to $B \cdot N$—identical when $N = K$, and *more* when $N > K$ (still negligible next to $2BKN$ MMA FLOPs).
- **The dependency is broken (the main benefit):** before the rewrite, the matmul's loop over $K$ needs `inv_rms`, which needs its own full pass over $K$ (`r_depth = 2`, so 2 passes). After it, both $K$-reductions are independent (`r_depth = 1`). They fuse into one pass, and the scale moves to the epilogue. Details in §9.

---

## 7. Floating-point caveat

The rule is exact over $\mathbb{R}$. In floating point, in general

$$
\operatorname{fl}\big(L(\beta_K(s') \odot a)\big) \;\ne\; \operatorname{fl}\big(\beta_J(s') \odot L(a)\big)
$$

because rounding happens at different points and intermediate magnitudes differ. In f16 in particular, unscaled activations can overflow (max $\approx 65504$) before they are divided by the RMS. This is why AR1 lives in `mkg` as an explicit pass you turn on, with dtype and dynamic-range guards, and not in `mkf` fusion, which must preserve semantics.

---

## 8. Commuting RMSNorm and MatMul

### 8.1 RMSNorm as an operator

For $X \in \mathbb{R}^{M \times K}$, a gain $\gamma \in \mathbb{R}^K$ and $\varepsilon > 0$:

$$
r(X)_m = \Big(\tfrac{1}{K}\textstyle\sum_k X_{m,k}^2 + \varepsilon\Big)^{-1/2}, \qquad \operatorname{RMSNorm}(X)_{m,k} = r(X)_m\, X_{m,k}\, \gamma_k
$$

Write row scaling and column scaling as diagonal matrices, $D_r = \operatorname{diag}(r) \in \mathbb{R}^{M \times M}$ and $\Gamma = \operatorname{diag}(\gamma) \in \mathbb{R}^{K \times K}$:

$$
\operatorname{RMSNorm}(X) = D_{r(X)}\, X\, \Gamma
$$

- $D_r$ multiplies from the **left**, so it scales rows. It is a broadcast along $K$: $\beta_K(r)$.
- $\Gamma$ multiplies from the **right**, so it scales columns. It varies along $K$.

### 8.2 RMSNorm is not linear, so it cannot commute with the matmul directly

$r$ depends on $X$: for $\varepsilon = 0$ and $c > 0$, $\operatorname{RMSNorm}(cX) = \operatorname{RMSNorm}(X) \ne c\operatorname{RMSNorm}(X)$ (while for $c < 0$, $\operatorname{RMSNorm}(cX) = -\operatorname{RMSNorm}(X)$). With $\varepsilon > 0$, it isn't even strictly scale-invariant, because $r(cX)(cX)$ shifts $\varepsilon$ to $\varepsilon / c^2$. Either way, RMSNorm is nonlinear. There is no operator $N'$ with $\operatorname{RMSNorm}(X)\,W = N'(XW)$ in general, because $r$ needs the rows of $X$, and $XW$ has already mixed them through $W$.

What _does_ commute is the scaling step once $r$ is fixed. AR1 applies to each $X$ separately: compute $s' = r(X)$ first, treat it as a constant, and apply §5.2.

### 8.3 The rewrite is associativity

The full `RMSNorm → MatMul` computation is a product of four matrices:

$$
Y = D_{r}\, X\, \Gamma\, W, \qquad r = r(X)
$$

Matrix multiplication is associative, so every way of placing the parentheses gives the same $Y$ over $\mathbb{R}$. Each grouping is a different algebraic form (an explicit `mkg` rewrite, not an `mks` schedule) that enables a different lowering:

| Grouping                       | Algebraic form / lowering                               | Passes over $K$    |
| ------------------------------ | ------------------------------------------------------- | ------------------ |
| $\big((D_r X)\,\Gamma\big)\,W$ | uncommuted: normalize, then gain, then matmul           | 2                  |
| $D_r\,\big((X\Gamma)\,W\big)$  | **AR1**: gain inside the mainloop, $D_r$ in the epilogue | 1                  |
| $D_r\,\big(X\,(\Gamma W)\big)$ | AR1 + **weight folding**: $W' = \Gamma W$ offline        | 1, and plain $XW'$ |

Two facts do all the work:

1. **Left and right multiplications commute:** $(D_r X)\,B = D_r\,(X B)$ for any $B$. This is AR1, with $L_m(x) = x\,\Gamma W$ (§5.4, last row).
2. **Right multiplications combine:** $(X\Gamma)\,W = X\,(\Gamma W)$. This is weight folding.

$\Gamma$ can't be moved to the left of $X$ because it acts on the $K$ side. That's the matrix version of "$\gamma$ fails (S)."

### 8.4 Commuting diagram

Let $M_B(A) = AB$ (right multiplication) and $S(r, Z) = D_r Z = \beta_N(r) \odot Z$ (row scaling). Then

$$
M_W \circ \operatorname{RMSNorm} \;=\; S \circ \big\langle\, r,\; M_{\Gamma W} \,\big\rangle
$$

where $\langle f, g\rangle(X) = (f(X), g(X))$ is the pairing. As a square:

$$
\begin{array}{ccc}
\mathbb{R}^{M \times K} & \xrightarrow{\;\;\operatorname{RMSNorm}\;\;} & \mathbb{R}^{M \times K} \\[4pt]
\Big\downarrow{\scriptstyle \langle r,\; M_{\Gamma W}\rangle} & & \Big\downarrow{\scriptstyle M_W} \\[4pt]
\mathbb{R}^{M} \times \mathbb{R}^{M \times N} & \xrightarrow{\;\;\;S\;\;\;} & \mathbb{R}^{M \times N}
\end{array}
$$

- **Top-right path (uncommuted):** normalize, then multiply. The matmul's $K$-loop depends on $r$, which needs its own $K$-loop (`r_depth = 2`).
- **Left-bottom path (AR1):** the two components of $\langle r, M_{\Gamma W}\rangle$ are **independent** $K$-reductions of the same $X$: the sum of squares, and the contraction with $\Gamma W$. They fuse into one pass (`r_depth = 1`), and $S$ is the epilogue.

_Proof that it commutes._ For each $X$, set $r = r(X)$. Then $M_W(\operatorname{RMSNorm}(X)) = (D_r X \Gamma) W = D_r (X \Gamma W) = S(r, M_{\Gamma W}(X))$ by associativity. $\blacksquare$

### 8.5 Written out in indices

$$
Y_{m,n} = \sum_k \big(r_m X_{m,k}\big)\,\gamma_k\,W_{k,n} \;=\; r_m \underbrace{\sum_k X_{m,k}\,\gamma_k\,W_{k,n}}_{\text{acc}_{m,n}}, \qquad r_m = \Big(\tfrac1K \underbrace{\textstyle\sum_k X_{m,k}^2}_{ss_m} + \varepsilon\Big)^{-1/2}
$$

$\text{acc}_{m,n}$ and $ss_m$ are both sums over $k$ that read the same $X_{m,\cdot}$ and don't depend on each other, so a single sweep over $K$ computes both.

### 8.6 Where floating point breaks associativity

Even in pure `f32`, floating-point `mul` and `add` are neither associative nor distributive, so rounding already differs slightly across groupings. In the spec's uncommuted IR, an intermediate narrowing cast makes the difference larger:

$$
Y = \operatorname{cast}_{\text{bf16}}\!\Big(\big(\operatorname{cast}_{\text{bf16}}(D_r X)\,\Gamma\big)\,W\Big)
$$

$\operatorname{cast}$ rounds to bf16 before multiplying by $\Gamma$ and $W$. After AR1, $X$ goes into $X\Gamma$ directly in bf16 and $D_r$ is applied in f32 in the epilogue before the final cast. The result is still close, but rounded differently, which is why AR1 is an explicit pass you turn on.

### 8.7 Extension: LayerNorm and MatMul

LayerNorm subtracts the row mean $\mu$ first (and optionally adds a bias $\beta \in \mathbb{R}^K$): $\operatorname{LN}(X) = D_r (X - \mu \mathbf{1}^\top) \Gamma + \mathbf{1}\beta^\top$. Expanding:

$$
\operatorname{LN}(X)\,W = D_r\big(X\,\Gamma W \;-\; \mu\,\underbrace{\mathbf{1}^\top \Gamma W}_{c^\top}\big) \;+\; \mathbf{1}\underbrace{(\beta^\top W)}_{b^\top}
$$

The vectors $c^\top = \mathbf{1}^\top\Gamma W$ (with $c_n = \sum_k \gamma_k W_{k,n}$) and $b^\top = \beta^\top W$ depend only on the weights and can be computed offline, leaving a rank-1 correction $-\mu c^\top$ and bias $+b^\top$ in the epilogue next to $D_r$.

One numerical caveat compared to RMSNorm: in LayerNorm, $r_m = \big(\operatorname{Var}(X_{m,\cdot}) + \varepsilon\big)^{-1/2}$ uses the **variance** $\frac{1}{K}\sum_k (X_{m,k} - \mu_m)^2$, not the mean square. Computing it in one pass via $\frac{1}{K}\sum_k X_{m,k}^2 - \mu_m^2$ risks **catastrophic cancellation** in floating point when $|\mu_m| \gg \sigma_m$, so production one-pass kernels use **Welford's online algorithm** (a tile-mergeable reduction rather than a plain `reduce<add>`).

---

## 9. The rewrite and why it's faster

### 9.1 The rewrite

AR1 moves the parentheses:

$$
\underbrace{\big((D_r X)\,\Gamma\big)\,W}_{\text{normalize, then multiply}} \;\;\longrightarrow\;\; \underbrace{D_r\,\big((X\Gamma)\,W\big)}_{\text{multiply, then scale the result}}
$$

The two are equal over $\mathbb{R}$ because matrix multiplication is associative. In indices, $r_m$ is constant along $k$, so it can be factored out of the sum:

$$
\sum_k (r_m X_{m,k})\,\gamma_k W_{k,n} = r_m \sum_k X_{m,k}\,\gamma_k W_{k,n}
$$

### 9.2 Why it's faster: when $r$ is needed

The FLOP count barely changes. What changes is when $r$ is needed.

**Before.** The matmul's loop over $K$ uses $r_m X_{m,k}$ from the very first tile, but $r_m$ depends on the whole row $X_{m,\cdot}$. So $K$ has to be swept completely to get $r$, and then swept again for the matmul (`r_depth = 2`). In practice this is usually two kernels: RMSNorm writes $X_{\text{norm}}$ to HBM, and the matmul reads it back.

**After.** The matmul's loop over $K$ no longer needs $r$. Both values are sums over $k$ of the same $X$ tiles, and neither depends on the other:

$$
\text{acc}_{m,n} = \sum_k X_{m,k}\,\gamma_k W_{k,n}, \qquad ss_m = \sum_k X_{m,k}^2
$$

One kernel makes a single sweep. Each $X$ tile is loaded once into shared memory and used for both the MMA and the sum of squares. The epilogue then computes $r_m$ and applies $Y_{m,n} = r_m\,\text{acc}_{m,n}$ in registers.

### 9.3 Memory traffic

For `RMSNorm → MatMul` with bf16 and $K = N = 4096$, counting **minimum compulsory traffic** (assuming L2 caches $X$ and $W$ across tiles):

|                                | Before (2 kernels)                             | After (1 fused kernel) |
| ------------------------------ | ---------------------------------------------- | ---------------------- |
| Read $X$                       | 2× (norm reads $X$, matmul reads $X_{\text{norm}}$) | 1×                     |
| Write $X_{\text{norm}}$        | 1×                                             | —                      |
| Read $W$                       | 1× (32 MiB)                                    | 1× (32 MiB)            |
| Write $Y$                      | 1×                                             | 1×                     |
| Kernel launches / global syncs | 2                                              | 1                      |

$X$ and $Y$ each take $2 \cdot B \cdot 4096$ bytes.

- **Prefill, large $B$** (e.g. $B = 4096$, so $X = Y = W = 32\text{ MiB}$): compulsory traffic drops from **160 MiB to 96 MiB** ($\approx 1.67\times$ less). Note that at $B = 4096$, the GEMM has arithmetic intensity $\sim 1365\text{ FLOP/byte}$ (well above H100's $\sim 295\text{ FLOP/byte}$ ridge point), so it is heavily **compute-bound**: eliminating the memory-bound RMSNorm kernel saves its wall-clock time (typically ~10–15% of total), not a $1.67\times$ speedup.
- **Small-to-medium $B$ and decode** (e.g. $B = 1\text{--}256$): here the workload is memory- or latency-bound, so saving $X_{\text{norm}}$ traffic, one kernel launch, and one global sync gives the largest relative speedup.

### 9.4 Smaller benefits

- **No `f32 → bf16` round-trip of $X_{\text{norm}}$:** $X$ is no longer cast to `f32`, scaled by $r$, and cast back to `bf16` before the matmul. (Without weight folding, `xs * gamma` in the mainloop still pulls operand A from SMEM into registers for `RS`-mode MMA plus extra bf16 ALU ops.)
- **With weight folding** ($W' = \Gamma W$ offline): removes `xs * gamma` from the mainloop completely, keeping $X$ in pure SMEM-to-MMA (`SS`) mode with zero register pressure for operand A.
- **Scale placement:** $B \cdot N$ multiplies by $r$ in the epilogue instead of $B \cdot K$ in the 2-kernel baseline (equal when $N = K$, *more* when $N > K$, fewer when $N < K$; against a 1-kernel 2-pass baseline, $B \cdot N$ vs. $B \cdot K \cdot (N / B_n)$). Negligible next to $2BKN$ MMA FLOPs either way.

### 9.5 Costs

- **Recomputation:** each threadblock along $N$ recomputes $ss_m$ for its rows. The **FLOP ratio** next to MMA is $\frac{2 B_m K}{2 B_m B_n K} = 1/B_n$, though on modern GPUs `ss += v * v` runs on **FP32 CUDA cores** (~15× lower peak throughput than BF16 Tensor Cores on H100). Because CUDA cores and Tensor Cores are separate pipes, this work can overlap with MMA provided SMEM reads and register pressure don't bottleneck it.
- **Different rounding:** the result is not bit-identical, and in f16 unnormalized activations can overflow before scaling. That's why AR1 is an explicit `mkg` pass with dtype guards.

---

## 10. The rewrite in code (Mojo, loops only)

Loop structure only: tensor types, the function signatures and the GPU tiling API are left out, and helpers like `load_tile` and `mma` stand in for real calls.

### 10.1 Scalar version: shows how the parentheses become loops

**Before:** $\big((D_r X)\,\Gamma\big)\,W$, two kernels, three sweeps over $K$.

```mojo
# ── Kernel 1: RMSNorm ── computes (D_r X) Γ and writes it to HBM
for m in range(M):
    var ss: Float32 = 0
    for k in range(K):                                  # sweep 1: compute r_m
        var v = x[m, k].cast[DType.float32]()
        ss += v * v
    var r = rsqrt(ss / K + eps)

    for k in range(K):                                  # sweep 2: needs r_m from sweep 1
        var xn = (x[m, k].cast[DType.float32]() * r).cast[DType.bfloat16]()
        x_norm[m, k] = xn * gamma[k]                    # HBM write

# ── Kernel 2: MatMul ── computes (...) W
for m in range(M):
    for n in range(N):
        var acc: Float32 = 0
        for k in range(K):                              # sweep 3: reads x_norm back from HBM
            acc += x_norm[m, k].cast[DType.float32]() * w[k, n].cast[DType.float32]()
        y[m, n] = acc.cast[DType.bfloat16]()
```

**After:** $D_r\,\big((X\Gamma)\,W\big)$, one kernel, one sweep over $K$.

```mojo
for m in range(M):
    for n in range(N):
        var acc: Float32 = 0
        var ss: Float32 = 0
        for k in range(K):                              # single sweep: both sums from the same x[m, k]
            var xk = x[m, k]
            acc += (xk * gamma[k]).cast[DType.float32]() * w[k, n].cast[DType.float32]()
            var v = xk.cast[DType.float32]()
            ss += v * v                                 # independent of acc
        # ── epilogue: D_r applied once, after the loop ──
        var r = rsqrt(ss / K + eps)
        y[m, n] = (acc * r).cast[DType.bfloat16]()
```

What changed:

- `r` moved from **before** the $k$-loop to **after** it.
- The $k$-loop no longer reads `r`, so the two sums fuse into one loop.
- `x_norm` no longer exists, so there is no HBM write or read for it.

> In this scalar form `ss` is recomputed for every `n`, an $N$-fold redundancy. That's only because of the scalar loop nest. In the tiled version below it's recomputed once per **N-tile**, about $1/B_n$ FLOP overhead (see §9.5).

### 10.2 Tiled version: the GPU loop structure

One threadblock owns the output tile $(m_0, n_0)$ of size $B_m \times B_n$ and loops over $K$ in chunks of $B_k$.

**Before:** one fused kernel that still needs two sequential sweeps over $K$ (`r_depth = 2`).

```mojo
var ss = zeros[BM]()                                    # f32
for k0 in range(0, K, BK):                              # sweep 1: prologue, r only
    var xs = load_tile(x, m0, k0)                       # [BM, BK]  HBM → SMEM
    for m in range(BM):
        for k in range(BK):
            var v = xs[m, k].cast[DType.float32]()
            ss[m] += v * v
var r = rsqrt(ss / K + eps)                             # barrier: needed before sweep 2

var acc = zeros[BM, BN]()                               # f32 registers
for k0 in range(0, K, BK):                              # sweep 2: X loaded from HBM again
    var xs = load_tile(x, m0, k0)
    var ws = load_tile(w, k0, n0)                       # [BK, BN]
    var xn = scale_rows(xs, r).cast[DType.bfloat16]() * gamma[k0 : k0 + BK]
    acc += mma(xn, ws)
store_tile(y, m0, n0, acc.cast[DType.bfloat16]())
```

**After:** one sweep, scale in the epilogue (`r_depth = 1`).

```mojo
var acc = zeros[BM, BN]()                               # f32 registers
var ss  = zeros[BM]()                                   # f32
for k0 in range(0, K, BK):                              # single sweep over K
    var xs = load_tile(x, m0, k0)                       # [BM, BK]  loaded ONCE
    var ws = load_tile(w, k0, n0)                       # [BK, BN]
    acc += mma(xs * gamma[k0 : k0 + BK], ws)            # bf16 (no f32 round-trip; RS-mode MMA unless W' = ΓW is folded)
    for m in range(BM):                                 # reuses xs already in SMEM
        for k in range(BK):
            var v = xs[m, k].cast[DType.float32]()
            ss[m] += v * v

# ── epilogue: D_r ──
for m in range(BM):
    var r = rsqrt(ss[m] / K + eps)
    for n in range(BN):
        y[m0 + m, n0 + n] = (acc[m, n] * r).cast[DType.bfloat16]()
```

### 10.3 Side by side

|                                     | Before                                           | After                                             |
| ----------------------------------- | ------------------------------------------------ | ------------------------------------------------- |
| Loops over $K$                      | 2, one after the other (prologue, then mainloop) | 1                                                 |
| $X$ loaded from HBM                 | 2×                                               | 1×                                                |
| Where $D_r$ is applied              | inside the mainloop, $B_m \times B_k$ per tile   | epilogue, $B_m \times B_n$ once                   |
| MMA input                           | `scale_rows(xs, r)` → cast → `* gamma`           | `xs * gamma` (bf16, no `f32` round-trip; register multiply / `RS` MMA) |
| With weight folding $W' = \Gamma W$ | —                                                | `acc += mma(xs, ws')`, pure SMEM-to-MMA (`SS`) mode                    |

The parentheses determine where the loop boundaries sit: a full-$K$ reduction (like $D_r$) inside $\big(\cdots\big)\,W$ must finish in its own pass before the $K$-loop starts (whereas tilewise ops like $\cdot\,\Gamma$ stream inside the $K$-loop), and whatever sits outside waits until the $K$-loop finishes.

---

## 11. GPU tiling, TMA warp specialization, and the Obelisk megakernel

### 11.1 Why each Task gets the full-row normalization for free

A natural first worry is: *normalizing requires gathering information from the full rows, so how can a tiled kernel do it without an extra pass?*

The key is that a Task does **not** need all $M$ rows — it only owns an output tile $Y[m_0 : m_0 + B_m,\; n_0 : n_0 + B_n]$ covering $B_m$ rows, and to compute that tile the MatMul **already has to stream every $K$-tile across the entire width of those exact $B_m$ rows**:

```text
         X  (M × K)                      W  (K × N)             Y  (M × N)
  ┌─────────────────────────┐          ┌───┬────┬───┐         ┌───┬────┬───┐
  │                         │          │   │    │   │         │   │    │   │
m0├═════╦═════╦═════╦═══════┤   ×      │   │ W  │   │   =   m0├───┼────┼───┤
  │ k=0 ║ k=1 ║ k=2 ║ ...   │          │   │col │   │         │   │Y_mn│   │  ← one Task
  ├═════╩═════╩═════╩═══════┤          │   │ n0 │   │         ├───┼────┼───┤
  │                         │          └───┴────┴───┘         └───┴────┴───┘
  └─────────────────────────┘                 n0                     n0
   ▲
   └── This Task ALREADY streams the entire width K of its BM rows!
```

Two facts fit together:

1. **SMEM capacity forces streaming over $K$.** A single $X$ tile ($B_m \times B_k = 128 \times 64$ in bf16) is only **$16\text{ KiB}$** and fits easily in an SMEM ring buffer, whereas the full row strip $X[m_0 : m_0 + B_m,\; 0 : 4096]$ is **$1\text{ MiB}$** and does not fit in SMEM (~228 KiB on H100). Each tile must be used and discarded before the next arrives.
2. **RMSNorm is fiberwise over rows.** Row $m$'s scale $r_m$ depends only on row $m$ across $K$ — never on other rows. Because the MatMul Task already touches 100% of $X[m_0 : m_0 + B_m,\; 0 : K]$, piggybacking `ss[m] += x^2` onto the same $X$-tiles gives the Task its exact normalization factors **for free** (zero extra HBM reads of $X$, zero communication with Tasks owning other rows).

> **Split-K bonus:** even in decode when $B$ is tiny and the scheduler splits $K$ across multiple SMs (so each SM only sees a slice of each row), AR1 still works. Both `acc` and `ss` are additive reductions, so each Split-K Task emits a partial `(acc_part, ss_part)`, and the final reduction Task sums both and applies `rsqrt(ss / K + eps)` once at the end.

### 11.2 Inside an SM: TMA, warp specialization, and pipe overlap (`mkt` Stage B)

In Obelisk's `mkt` abstract machine, each SM partitions a Task into isolated warp roles connected by bounded FIFO channels (`mkt.channel`) of linear SMEM pages (`mkt.page`):

```text
@loader (TMA) ──[ch_x, ch_w]──► @consumer (Tensor Cores + FP32) ──[ch_out]──► @storer (TMA)
```

Compare how those hardware units execute over time in a single fused Task **before vs. after AR1**:

**Before AR1 (2 passes over $K$, `r_depth = 2`):**

```text
Time ──────────────────────────────────────────────────────────────────────────────►
@loader (TMA): [ load x(0..63)         ] (drain) [ load x(0..63) + w(0..63)      ]
FP32 ALU:      [ ss += x^2             ] [rsqrt] [ x * r -> cast                 ]
Tensor Core:   [ ░░░░░░ 100% IDLE ░░░░░] [IDLE ] [ WGMMA (stalled on RS prep)    ]
@storer (TMA): [ ░░░░░░░░░░░░░░░░░░░░ IDLE ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ ] [store]
```

- **Idle Tensor Cores:** for all 64 steps of Pass 0, `@loader` pumps `x` pages through TMA while Tensor Cores sit 100% idle waiting for `ss`.
- **Inter-pass drain bubble:** `@consumer` must drain `ch_x`, run a reduction across $K$ to compute `rsqrt`, and only then start Pass 1.
- **2× TMA traffic for $X$:** `@loader` re-issues TMA transfers for every `x_page` a second time alongside `w`.
- **Polluted mainloop:** Pass 1 scales `x * r` and casts to `bf16` inside the `K`-loop, adding register pressure and forcing `RS`-mode MMA.

**After AR1 (1 pass over $K$, `r_depth = 1`):**

```text
Time ──────────────────────────────────────────────────────────────────────►
@loader (TMA): [ load x(0..63) + w(0..63)                   ] [prefetch next Task!]
Tensor Core:     [ WGMMA(x, w) ──────────────────────────── ]
FP32 ALU:        [ ss += x^2 (overlapped on same x_page!)   ] [rsqrt, acc*r]
@storer (TMA):                                                             [store]
```

- **Concurrent hardware pipes:** Tensor Cores (`mma_async`) and FP32 CUDA cores are separate execution units. While Tensor Cores execute an MMA on `(x_page, w_page)`, FP32 units accumulate `ss += x^2` on the *same* `x_page` already resident in SMEM, hiding most of RMSNorm behind MMA latency.
- **Single TMA load and single linear page lifetime:** `@loader` issues one TMA load per `x_page`, pushes it into `ch_x`, `@consumer` uses it for both MMA and `ss`, and immediately recycles the SMEM page back into the ring buffer.
- **Zero-traffic epilogue:** when the `K`-loop finishes, `acc` (`[BM, BN]` in `f32`) is already live in registers (or TMEM on Blackwell) waiting to be cast to `bf16` and handed to `@storer`. Applying `r = rsqrt(ss / K + eps)` and `acc * r` right before the cast adds zero HBM or SMEM traffic.
- **Clean register budget with weight folding ($W' = \Gamma W$):** `x_page` feeds `mma_async` directly from SMEM (`SS` mode), helping `@consumer` stay within its declared `mkt.role` register budget.

### 11.3 Across SMs: persistent megakernel Tasks & Events (`mkt` Stage A)

Even in a persistent megakernel without host launch overhead, fusing into **1 Task family** beats **2 Task families** (`@rms_norm` → `mkt.events` → `@matmul`):

| Megakernel resource | 2 Task families (`@rms_norm` → `ev` → `@matmul`) | 1 Task family (AR1 fused) |
| --- | --- | --- |
| **HBM buffer (`mkt.gbuffer`)** | Must allocate $X_{\text{norm}}$ ($[B, K]$) + track WAR reuse events | **Eliminated** — $X_{\text{norm}}$ never exists |
| **Cross-SM sync (`mkt.events`)** | Every MatMul Task `(ti, tj)` must `event_wait` until RMSNorm finishes the *entire* row `ti` across $K$ (blocks `stream_step` pipelining) | **Eliminated** — zero cross-SM Events between norm and matmul |
| **GPU-wide Tensor Core utilization** | `@rms_norm` wave is memory-bound and leaves Tensor Cores idle across the GPU | Tensor Cores fire on `k = 0` of the very first Task |
| **Task-to-Task TMA overlap** | Two Task waves and phase transitions | `@loader` prefetches `k = 0, 1` of the next Task while `@consumer`/`@storer` run the short epilogue |

> **When $N$ is huge (e.g. `lm_head` with $N = 128{,}000 \Rightarrow 1000$ $N$-tiles):** recomputing `ss` in every `(ti, tj)` Task stops being cheap. Even there, Rule AR1 still wins: a tiny Task family can compute **only** `inv_rms: [B, 1]` ($4B$ bytes, L2-resident) while the MatMul Tasks stream raw $X$ and apply `inv_rms` in the epilogue — still avoiding the full $X_{\text{norm}}: [B, K]$ HBM buffer.
