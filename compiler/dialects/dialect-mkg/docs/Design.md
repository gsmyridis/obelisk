# `mkg` design

`mkg` is the first level of the compiler: a tensor program as a graph of whole-tensor math. This file
records the decisions behind it. What each op, type and pass does is documented in the code, starting
at the crate map in [`lib.rs`](../src/lib.rs).

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md), and "Criterion N" refers to the design
criteria in [`CLAUDE.md`](../../../../CLAUDE.md). The rewrites are specified in
[`AlgebraicRewrites.md`](AlgebraicRewrites.md), and the next level in
[`dialect-mkf/docs/Design.md`](../../dialect-mkf/docs/Design.md).

---

## 1. Place in the pipeline

```text
Python front end
      │  builds
      ▼
     mkg     whole-tensor math; algebraic rewrites
      │
      ▼
     mkf     kernels inside the same mkg.graph; structural fusion
      │
      ▼
     mks     a schedule attached to each kernel
      │
      ▼
     mkt     Tasks, Events, HBM buffers, roles
      │
      ▼
    mkgen    Mojo source for one GPU architecture
```

The crate depends on `common` and Pliron only ([`Cargo.toml`](../Cargo.toml)), so nothing in `mkg` can
refer to axes, schedules, tile sizes or a `TargetSpec`.

`mkg` is not discarded when a program is lowered. `mkg.graph` stays the container of the program and
`mkg.tensor` the type of the values between kernels until `mks → mkt` turns them into Task families
and HBM buffers ([ADR 4](#adr-4-mkf-and-mks-reuse-mkggraph-and-mkgtensor)).

---

## 2. Tensors

```text
mkg.tensor <[B, 4096], f16, gpu:0>      // B is a symbol
mkg.tensor <[2, 1, 4, 8], bf16, gpu:0>
mkg.tensor <[], f32, cpu:0>             // rank 0
```

- **Values, not buffers.** A tensor has no strides, padding, layout or alignment. Those belong to `mkt`
  and `mkgen`.
- **Two symbols are equal if they have the same name**, and only then. `mkg` never assumes that `A == B`
  or that a symbol is 1 ([ADR 1](#adr-1-ranks-are-known-and-symbols-are-never-guessed)).
- **The parser accepts a negative size** and the verifier rejects it. That way the error says which
  dimension is wrong, instead of where the text stopped making sense.
- **`mxfp4` is an element type for weights only.** Its elements are real numbers of 4 bits, but 32 of them along
  the second-to-last dimension share a scale, so none can be read alone. The graph's verifier accepts such a
  tensor only as the right operand of a product, directly or after a `take`. The type says nothing about where
  the scales are stored: that is a layout, and belongs to `mkgen`.
- **A size of 0 is valid here.** An empty tensor is sound mathematics; `mks` requires positive sizes for
  what it schedules.

---

## 3. The graph and its contract with the caller

`mkg.graph` is the unit of compilation. Its signature is a `builtin.function` type and its body one SSA
block that ends in `mkg.output`.

A front end that traces a program knows the types of the inputs from the start, but those of the results
only at the end. So the builder has two steps: `GraphOp::new` takes the inputs, and
`GraphOp::set_output` ends the body and completes the signature.

A verified graph promises, and expects, three things:

1. **Every result is a fresh buffer.** No result aliases an input.
2. **Inputs are read-only, except those that an op updates in place.** Today these are KV
   caches: `mkg.cache_append` writes one row into its cache, and `mkg.decode_attention`, which replaces
   it, into two. The verifiers of both require a cache to be an input of the graph with no other use. Then no other op can observe the change,
   and values stay immutable as far as the graph can tell. The caller sees the new contents after a run.
3. **Every symbol appears in the type of an input.** If two inputs use `B`, their sizes must be equal.
   The host checks this once at launch, so a kernel never checks a shape.

Pliron's `IsolatedFromAboveInterface` declares that a body uses no outside value but does not check it.
The graph's verifier therefore walks the whole body, nested regions included, and checks both this and
rule 3.

---

## 4. Ops

The table of ops is in [`lib.rs`](../src/lib.rs), and the exact rules are on each op. The decisions that
shaped them:

- **Broadcasting is an op, not a rule of `add` and `mul`.** A scale per row and a gain per column of a
  `[B, 2048]` tensor differ only in the `dims` of their `mkg.broadcast`, and both rewrites in
  [`AlgebraicRewrites.md`](AlgebraicRewrites.md) turn on that difference. It costs nothing at run time:
  lowering folds a broadcast into the access map of the kernel that reads it.
- **`matmul` is the exception**, and broadcasts its batch dimensions. It does so only along a literal
  `1`:

  | lhs            | rhs          | result          | Rule                                     |
  | -------------- | ------------ | --------------- | ---------------------------------------- |
  | `[M, K]`       | `[K, N]`     | `[M, N]`        |                                          |
  | `[K]`          | `[K, N]`     | `[N]`           | a vector on the left is a row            |
  | `[M, K]`       | `[K]`        | `[M]`           | a vector on the right is a column        |
  | `[K]`          | `[K]`        | `[]`            |                                          |
  | `[1, 4, 8]`    | `[B, 8, 16]` | `[B, 4, 16]`    | a literal 1 is repeated                  |
  | `[2, 1, 4, 8]` | `[3, 8, 16]` | `[2, 3, 4, 16]` | batch dimensions are aligned at the right |
  | `[A, 4, 8]`    | `[B, 8, 16]` | error           | `A` and `B` may differ                   |

- **`silu` stays one op.** Split into `sigmoid` and `mul`, it would round twice in `bf16`.
- **`reduce` drops the dimensions it reduces**, so there is one way to write a norm and not a second one
  with a trailing `1`.
- **The combiner of a `reduce` is an attribute.** Shape rules, lowering and fusion do not depend on it, so
  they are written once. Three things do: the value an accumulator starts from, the rewrites that may
  move an op past the reduction, and the emitted code. `mkf.reduce` and `mkt.tile_reduce` carry the same
  attribute. `mkg.argmax` is its own op, because it returns a position and not a combined element.
- **`gather`, `decode_attention`, `gated_delta`, `argmax` and `top_k_softmax` are structured ops.** No `mkf.kernel` can express them, so they
  describe how they split into Tasks through `StructuredOpInterface` and keep their form down to `mks`.

- **Attention is written as separate ops and compiled as one** (ADR 7). `slice`, `reshape`, `rope`,
  `cache_append` and `attention` exist for the front end, and `fuse_attention` replaces them.

- **A mixture of experts is written with `take` and `vecmat`.** `take` selects slices along the first dimension
  by a tensor of positions, and is a view: lowering folds it into the access map of the kernel that reads it, as a
  [gathered entry](../../dialect-mkf/docs/Design.md). `vecmat` multiplies each row by a matrix of its own, which
  `matmul` cannot say without a dimension of size 1 per row. Both are general, and nothing in the compiler knows
  about experts. `gather` stays for copying rows of a table.

`mkg` grows when a workload needs it. `reduce <max>` is planned.

### Verification

What a builder creates always verifies, because `new` and the verifier call the same shape function. Text
IR and hand-built ops get the same checks. An op whose operands and result have one type, such as
`relu`, `silu`, `rsqrt`, `add` and `mul`, has no verifier of its own (`verifier = "succ"`): its operand types and its list
of interfaces are the whole check.

---

## 5. Decisions and rejected alternatives

### ADR 1: Ranks are known and symbols are never guessed

- **Decision:** a dimension is an integer or a named symbol. Contraction and broadcasting never
  speculate that two symbols are equal or that one is 1.
- **Why:** checks of shapes inside a kernel are forbidden, so what is not proven here cannot be proven
  later. Names let the compiler prove that `[B, 4096]` and `[B, 4096]` match across a whole layer, which
  fusion and Event analysis need, without an algebra solver or run-time guards.
- **Rejected:** anonymous sizes (`?`) and unranked tensors, as in MLIR's `tensor<?x4096xf16>` and
  `tensor<*xf16>`. They force the compiler to refuse a fusion or to guard it at run time.

### ADR 2: The device is part of the type

- **Decision:** every `mkg.tensor` has a device, and `SingleDeviceInterface` requires the tensors of an
  op to share one.
- **Why:** a wrong placement is a type error before anything is lowered, and `mkf` cannot fuse across
  devices by accident, because `mkf.kernel` has the interface too. Graphs over several GPUs can later add
  explicit transfer ops.
- **Rejected:** a placement attached late in the compiler, which lets an illegal fusion happen first.

### ADR 3: The body is an ordinary SSA block

- **Decision:** a value is defined before it is used. The body is not an MLIR "graph region", which
  allows cycles and any order.
- **Why:** the forward pass of a network has no cycles, and this way the order of the ops is already a
  topological order that every pass can rely on.

### ADR 4: `mkf` and `mks` reuse `mkg.graph` and `mkg.tensor`

- **Decision:** neither defines a graph container or a tensor type of its own.
- **Why:** the checks of the graph (isolation, symbols, signature) exist once, and a graph may hold `mkg`
  ops and kernels at the same time while it is being lowered.
- **Rejected:** one container and one tensor type per level, which duplicates the checks and forces every
  op to be converted at once.

### ADR 5: Changes to the algebra are explicit passes

- **Decision:** a transform that changes rounding, such as moving `inv_rms` past a matmul, is an
  `mkg → mkg` pass with a switch.
- **Why:** the effect on precision can be seen and turned off, and fusion in `mkf` stays purely
  structural (Criterion 2). The compiler does not search the space of rewrites, as TASO and Mirage do.

### ADR 6: `matmul` takes the dtype of its result

- **Decision:** `MatmulOp::new` has a `result_dtype` argument.
- **Why:** tensor cores compute mixed products such as `bf16 @ bf16 -> f32` directly. With the dtype on
  the op, the graph does not need a `cast` behind every matmul to say so.

### ADR 7: Attention is several ops in the graph and one Task on the GPU

- **Decision:** a model writes the split into heads, the norms of queries and keys, the rotation, the
  appends to the caches and attention as separate ops. The first pass, `fuse_attention`, turns them into
  one `mkg.decode_attention`, which keeps its form down to `mkt`.
- **Why separate:** the graph says what a model computes, and where it rounds. The norm in the kernel
  stays in `f32` until after the rotation, while a norm elsewhere is rounded to `bf16`. With one op this
  difference was written only in the kernel.
- **Why fused:** the steps before attention touch one token. As Tasks of their own they would add Event
  waits to every layer
  ([Performance Choices](../../../../docs/performance/Choices.md#prepare-the-new-token-inside-the-attention-task)).
- **Why an error if it fails:** the kernel has exactly one sequence of steps. A graph with another one
  is refused with the reason and the line of the model, never computed differently.
- **How the norm is found:** it is one op, `mkg.rms_norm`, until this pass has run (ADR 8).
- **What this leaves open** is in [Improvements](../../../../docs/Improvements.md#structure).
- **Rejected:** one attention op with an option for each step. Each new model would add an option, and
  every level down to the kernel would have to carry it.
- **Rejected for now:** a fused op that carries the steps as a body of ops, from which `mkgen` emits their
  code. It would accept other steps on the heads of one Task without a new slot. But
  no model that we compile needs other steps. What GPT-OSS added, a sliding window and sinks, belongs to
  the softmax and not to the steps before it. A norm over all heads, as in OLMo 2, would not fit
  either, because a Task sees one KV head. In return, `mkt`, the split of Tasks, `mkgen` and the CPU
  reference would each have to handle the body, with values spread over the lanes of a warp. A layer
  without RoPE needs only optional inputs, which `mkg` and the Apple target have. Reconsider when two models need different steps on the heads
  of one Task.

### ADR 8: A norm is one op until attention is fused

- **Decision:** the front end writes `mkg.rms_norm`. `fuse_attention` takes the norms of queries and keys,
  and `expand_rms_norms` then writes the others out in sums, products and functions of an element.
- **Why one op:** the attention kernel has a place for this norm. A pass that had to recognize it in the
  written-out form would recover structure that the model had (Criterion 1), and would break when the
  form changes.
- **Why written out so early:** the rewrites and all dialects below then need no rule for norms. Moving
  the scale past a matmul asks only whether a factor is constant along a row.
- **Rejected:** keeping the op down to `mkf`, where every pass would need to know it, and writing it out in
  the front end, which is what forced the recognition.
- **Other norms** are written with the small ops from the start and need no op, as long as they are not
  steps of attention.
