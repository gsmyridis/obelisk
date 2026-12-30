# `mkf` design

`mkf` is the second level of the compiler: the math of `mkg`, arranged into kernels so that ops can be
fused. This file records the decisions behind it. What each op, type and pass does is documented in the
code, starting at the crate map in [`lib.rs`](../src/lib.rs).

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md), and "Criterion N" refers to the design
criteria in [`CLAUDE.md`](../../../../CLAUDE.md). The fusion rules are in [`FusionRules.md`](FusionRules.md).
Schedules, Task phases and Events belong to
[`dialect-mks/docs/Design.md`](../../dialect-mks/docs/Design.md).

---

## 1. Place in the pipeline

- **Before:** `mkg`, whole-tensor math. Everything that changes the algebra has happened there.
- **Here:** each `mkg` op becomes a kernel, and kernels are fused. The crate depends only on `common` and
  `dialect-mkg`, so nothing in it can refer to a schedule, a tile size or a `TargetSpec`.
- **After:** `mks` attaches a schedule to each `mkf.kernel` as one more attribute, and derives from it when
  each op runs. It neither copies nor changes the ops.

The program remains an `mkg.graph`, and the values between kernels remain `mkg.tensor`s
([ADR 4 of `mkg`](../../dialect-mkg/docs/Design.md#adr-4-mkf-and-mks-reuse-mkggraph-and-mkgtensor)).

---

## 2. The representation

### 2.1 A kernel is an iteration space

A matmul is `C[d0, d1] = sum over d2 of A[d0, d2] * W[d2, d1]`. An `mkf.kernel` is this formula as an op:

```text
y = mkf.kernel (x, w) [in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
                       out_accesses: mkf.accesses [[d0, d1]]]
    : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>)
   -> (mkg.tensor <[B, 4096], f16, gpu:0>) {
  ^body(a: mkf.field <{d0, d2}, f16>, b: mkf.field <{d1, d2}, f16>):
    s = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
    t = mkf.cast (s) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>);
    mkf.yield (t)
}
```

Each fact is stated once:

| Fact                                       | Stated by                                     |
| ------------------------------------------ | --------------------------------------------- |
| sizes, stored dtypes, device               | the `mkg.tensor` types of operands and results |
| which axis indexes which dimension         | the access maps in the header                 |
| what each value varies over, and its dtype | the `mkf.field` types in the body             |

The size of an axis is not written down. `KernelOp::axis_dims` reads it off the tensors through the access
maps, as MLIR's `linalg.generic` derives its loop ranges.

The body has no loops, tiles or phases. It is a list of ops on whole fields, and `mks` derives from the
schedule what runs before, during and after the stream.

### 2.2 Axes are numbered, not named

- Two kernels that do the same have the same types and attributes, whatever names a front end used.
- A set of axes (`AxisSet`) is a 32-bit mask, so a union or a subset test is one instruction. This limits
  a kernel to 32 axes (`AxisId::MAX`).
- Fusion renames axes with a table of numbers, so names cannot clash.

### 2.3 Fields have a set of axes, not a shape

A tensor type cannot serve inside a kernel:

- For a square weight, `[4096, 4096]` does not say whether it is read as `[d2, d1]` or `[d1, d2]`.
- In `x * inv_rms` with shapes `[B, K]` and `[B]`, matching dimensions from the right would pair `K` with
  `B`. With axes, `{d0, d2}` and `{d0}` can only be matched in one way.

A field's axes are a set because their order means nothing inside a kernel. Order exists where a tensor
lies in memory, and there the access map gives it. So `{d1, d2}` and `{d2, d1}` are the same type.

Every value in a body is a field, including arguments, constants (`{}`) and what is yielded. "Virtual
tensor" is not the name of the type, because some of these values are stored in HBM and some are not.

### 2.4 Access maps are projected permutations

Each dimension of a tensor is indexed by one axis, by a pinned `0` or by a value that another operand
holds, and no axis occurs twice in a map:

| Map                     | Example, for a kernel over `d0, d1, d2` | Allowed |
| ----------------------- | ---------------------------------------- | ------- |
| some of the axes        | `[d0, d1]`                               | yes     |
| in another order        | `[d2, d1]`                               | yes     |
| a size-1 dimension      | `[0, d1]`, `[d0, 0]`                     | yes     |
| a position read at run time | `[in1, d2, d1]`                      | yes, in an input |
| a diagonal              | `[d0, d0]`                               | no      |
| a window                | `[d0 + d1]`                              | no      |
| a reshape               | `[d0 / 64, d0 % 64]`                     | no      |

With this rule, aligning two kernels is a table lookup, and the part of a tensor that a Task touches is
always a box. That covers the ops of a transformer without a polyhedral solver. A constant offset
(`d0 + c`, for slices) would keep both properties and can be added when a workload needs it.

A pinned `0` is dropped from the field. Otherwise a size-1 dimension would add an axis that every later
stage has to skip.

**A gathered entry `inN`** says that operand `N`, a tensor of integers, holds the position. The weights of
one expert per row are the example, where operand 1 has the experts `[d0, d1]` of each row:

```text
in_accesses: [[d0, d3], [d0, d1], [in1, d3, d2]]      x, ids, W: y[d0, d1, d2] = Σ x[d0, d3] W[ids[d0, d1], d3, d2]
```

The field of `W` has the axes `{d0, d1, d2, d3}`, because its elements depend on the axes of the positions too.
The body does not see where they came from. An operand that holds positions is an input with an integer
dtype, its own map has axes only, and it is not itself gathered.

A Task still touches a box, but where it starts along that dimension is known at run time only. So `mks` treats
the whole dimension as read when it plans Events, and gives a Task one position (rule S6). Which Tasks exist
and what they wait for does not depend on the values (Criterion 6).

The result maps are in the header too, although the yielded fields nearly determine them, because fusion
and Event analysis then never look into a body, and because only a map can say where a pinned `0` goes.

### 2.5 Body ops: two interfaces

- `ElementwiseOpInterface`: the result has the axes of all operands together. Broadcasting is therefore
  implied: `mul` of `{d0, d2}` and `{d2}` has the axes `{d0, d2}`.
- `ReduceOpInterface`: the same, minus the axes that the op reduces.

Decisions:

- **`mkf.contract` is an op**, not a multiply and an add in a scalar body. It reaches `mkt` and `mkgen` as a
  contraction, so nobody has to recognise a matmul again (Criterion 1).
- **The result dtype of a reduction is its accumulation dtype.** Lowering a matmul with an `f16` result
  makes a `contract` to `f32` and a `cast` to `f16`, so every rounding is visible in the IR (Criterion 2).
- **Elementwise ops are separate ops** and not one `map` with a function attribute, so each has its own
  arity and dtype rules. They are not nested in scalar regions either, so ops can share values, and no
  second fusion is needed inside a kernel.

---

## 3. Examples

### 3.1 RMSNorm and matmul in one pass

With `r = 1 / rms(x)`, the rewrite AR1 in `mkg` has already turned `((x * r) * g) @ w` into
`((x * g) @ w) * r`. SF2 and SF3 then give one kernel (tensor types left out):

```text
y = mkf.kernel (x, g, w) [in_accesses: mkf.accesses [[d0, d2], [d2], [d2, d1]],
                          out_accesses: mkf.accesses [[d0, d1]]] {
  ^body(x: mkf.field <{d0, d2}, bf16>, g: mkf.field <{d2}, bf16>, w: mkf.field <{d1, d2}, bf16>):
    xf   = mkf.cast (x) : (mkf.field <{d0, d2}, bf16>) -> (mkf.field <{d0, d2}, f32>);
    sq   = mkf.mul (xf, xf) : mkf.field <{d0, d2}, f32>;
    ss   = mkf.reduce <add> (sq) reduce {d2} : mkf.field <{d0}, f32>;
    xg   = mkf.mul (x, g) : mkf.field <{d0, d2}, bf16>;
    acc  = mkf.contract (xg, w) reduce {d2} : mkf.field <{d0, d1}, f32>;
    k    = mkf.const <0.000244140625> : mkf.field <{}, f32>;
    eps  = mkf.const <1.0e-5> : mkf.field <{}, f32>;
    mean = mkf.mul (ss, k) : mkf.field <{d0}, f32>;
    var  = mkf.add (mean, eps) : mkf.field <{d0}, f32>;
    r    = mkf.rsqrt (var) : mkf.field <{d0}, f32>;
    sc   = mkf.mul (acc, r) : mkf.field <{d0, d1}, f32>;
    out  = mkf.cast (sc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, bf16>);
    mkf.yield (out)
}
```

AR2 also folds `g` into `w`, which removes the operand `g` and the op `xg`.

### 3.2 A SwiGLU block in two kernels

`y = x + (silu(n @ Wg) * (n @ Wu)) @ Wd` with `n = rms_norm(x)` becomes, after both rewrites:

```text
g = kernel (x, wu', wg') {               // one pass over d2 = 2048
  ss       = reduce <add> (cast (x)^2)
  r        = rsqrt (ss / 2048 + eps)
  up, gate = contract (x, wu'), contract (x, wg')
  yield silu (cast (gate * r)) * cast (up * r)
}
y = kernel (g, wd, x) {                  // one pass over d2 = 6144
  yield x + cast (contract (g, wd))      // x is read as [d0, d1]
}
```

The three reductions of the first kernel share `x` (SF3). Everything behind them is epilogue (SF1).

---

## 4. Dynamic routing

Routing to experts picks a fixed number of experts per row, so the amount of work is static and only the
address of a weight is not. A gathered entry (§2.4) is all it takes, and Tasks and Event counts stay static
(Criterion 6).

Grouping the rows by expert would read each weight once, but then the amount of work per expert depends on the
data ([idea](../../../../docs/Improvements.md#group-rows-by-expert)). That would need a region op of its own.

---

## 5. Rejected alternatives

| Alternative                                        | Why not                                                                     | Criterion |
| -------------------------------------------------- | --------------------------------------------------------------------------- | --------- |
| scalar bodies, as in MLIR `linalg.generic`         | a matmul becomes `mulf` and `addf`, and a later stage must recognise it     | 1         |
| kernels as opaque library calls                    | axes and the parts of tensors that a Task reads cannot be seen              | 1, 5      |
| tile shapes in the graph, as in Mirage's `threadblock::Graph` | the math would depend on the schedule                            | 2         |
| polyhedral sets, or equality saturation            | more than projected permutations need; saturation may hide rounding changes | 2         |
| elementwise ops in nested scalar regions           | one more level of nesting, a second fusion pass, and no shared values       |           |
