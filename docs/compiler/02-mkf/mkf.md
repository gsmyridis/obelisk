# Dialect `mkf`

`mkf` is the schedule-free, target-independent, middle IR for structural fusion, sitting between whole-tensor graph math (`mkg`) and the target-informed, target-neutral scheduling (`mks`) and persistent execution (`mkt`) dialects (with target-specific codegen deferred to `mkgen -> Mojo`). It is a **loop-free, value-semantic, iteration-space IR**.

First, we will describe the concepts and the resulting IR, and then we will look at the different fusions and optimisations we will perform, which will justify the design of the IR itself.

## Iteration Space and Axes

An **iteration space** is the multidimensional coordinate grid of all logical points $(d_0, d_1, \dots, d_{n-1})$ over which a kernel computes.

For example, a matrix multiplication:

```text
C[M, N] = sum_K A[M, K] * B[K, N]
```

has a three-dimensional iteration space: `(d0: [0, M), d1: [0, N), d2: [0, K))`. Each axis `d0, d1, d2` is one dimension of that grid. `d0` iterates over the output's rows, `d1` over the output's columns and `d2` over the reduction axis.

We note the distinction between dimension and axis. The former refers to the component of an `mkg.tensor`'s shape, while the latter refers to a component of the iteration space.

Axes can be divided into two exclusive categories, free and reduction.

An axis is free when it survives into the kernel's output and is not collapsed by a reduction. Different coordinates along a free axis are completely independent -- computing `C[i, j]` never depends on `C[i+1, j]`. Consequently, free axes can be partitioned freely across the GPU's SMs into parallel tasks with zero cross-task coordination.

On the other hand, when an axis is collapsed / accumulated by a reduction, and does not appear in the kernel's output, it is a reduction axis. All coordinates along a reduction axis combine into the same output element (every `d2 in [0, K)` contributes to the same `C[d0, d1]`). As a result, reduction axes cannot be trivially split across independent tasks (without split-K + cross-SM reduction). Instead, each task loops over them sequentially while accumulating in registers / TMEM.

## Loops

**Loop-free** means that the IR declares the iteration space and what math happens across its axes, without writing explicit `for` loops, loop nesting orders, step sizes, or mutable loop-carried accumulators.

To understand the difference, let's look at the same matmul in loop-based IR versus a loop-free iteration space IR.

The loop based IR

```mlir
// Loop-based IR
for d0 in 0..M:
  for d1 in 0..N:
    acc = 0.0
    for d2 in 0..K:
      acc += A[d0, d2] * B[d2, d1]

    C[d0, d1] = acc
```

The loop-free IR needs to declare the iteration-space, map the input and output indices to each axis, and express the mathematics without loops.

```mlir
// Loop-free iteration-space IR

// Iteration space (axes + free / reduction role)
axes:
  m: [0, M) (free)
  n: [0, N) (free)
  k: [0, K) (reduction)

// Index mapping (tensor coordinates <-> axes)
inputs: A(m, k), B(k, n)
outputs: C(m, n)

// Math (pure equations over indexed values, no loops)
C(m, n) = sum over k (A(m, k) * B(k, n))
```

The loop-based and loop-free IRs are not equivalent -- you cannot map the one to the other with a bijective map. In other words, they do not express the exact same information.
A loop-free IR has intentionally less information -- it omits loop order, tiling and execution schedule. A single loop-free `matmul` corresponds to multiple different loop-based programs with different loop orders, different tilings, split-K, etc. A loop-free IR is declarative, while loop-based is procedural.

You can think of a loop-free IR as representing the quotient (equivalence class) of all valid schedules for a tensor expression.

Lowering (`loop-free -> loop-based`) is easy and exact: you already know which axes are free versus reduction, so you pick a schedule and materialize loops directly.
Raising (`loop-based -> loop-free`) is harder and more brittle: once you lower to explicit loops and mutable state you have mixed math with one arbitrary loop order, tiling etc.

For this reason `obelisk` stays loop-free in `mkf` for fusion, adds scheduling choices explicitly in `mks`, and only commits to concrete execution later in the end of the pipeline.

## `mkf.field`

As opposed to `mkg.tensor` that represents a tensor read from or written to HBM, `mkf.field` represents any value local to the kernel's iteration space (block arguments loaded from HBM, fused "virtual-tensor" intermediates that live only in registers/SMEM, and yielded outputs).
It stores an unordered set of axes that vary, and its `dtype`.

```mlir
mkf.field<{d0, d1}, f32>
```

`mkf.field` can be thought of as a function from the iteration space to an element type, i.e. `mkf.field: IS -> dtype`; in other words, it is a scalar field.
In `mkf.field<{d0, d1}, f32>`, `{d0, d1}` is not a tensor shape or a memory layout. It is a set of coordinates of the iteration space `I` that the function depends on (its varying axes).

## `mkf.kernel`

`mkf.kernel` represents one GPU kernel: everything that is computed between reading tensors from HBM and writing results back to it.

Its operands and results are `mkg.tensor`s. Its body is a list of ops on `mkf.field`s and ends in `mkf.yield`, which names the fields that become the results:

```mlir
%y = mkf.kernel (%x, %w) [
    in_accesses:  [[d0, d2], [d2, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f16, gpu:0>, mkg.tensor<[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor<[B, 4096], f16, gpu:0>) {
  ^body(%a: mkf.field<{d0, d2}, f16>, %b: mkf.field<{d1, d2}, f16>):
    %s = mkf.contract (%a, %b) reduce {d2} : mkf.field<{d0, d1}, f32>
    %t = mkf.cast (%s) : (mkf.field<{d0, d1}, f32>) -> (mkf.field<{d0, d1}, f16>)
    mkf.yield (%t)
}
```

There are three things to read in it.

**The access maps connect tensors to axes.** `in_accesses` has one list per operand and `out_accesses` one per result. `[d2, d1]` for `%w` says that its rows are indexed by `d2` and its columns by `d1`. The kernel stands for the formula `y[d0, d1] = sum over d2 of x[d0, d2] * w[d2, d1]`.

**The sizes of the axes follow from the maps.** `%x` is `[B, 4096]` and is read as `[d0, d2]`, so `d0` has size `B` and `d2` has size 4096. Every tensor that uses an axis has to agree on its size.

**The body says what is computed, not when.** `%a` is not a tile and not the whole tensor, but the value of `x` at any point `(d0, d2)`. There is no loop over `d2`. The op `mkf.contract` says that the axis is summed away, and `%s` no longer depends on it. How the axes are cut into tiles, and which of them becomes a loop, is decided in `mks`.

The body may only use its block arguments and what it computes itself. Everything that a kernel reads from HBM is therefore in its operand list, which is what fusion and the analysis of dependencies between kernels look at.

Each op of `mkg` first becomes a kernel of its own, and fusion then merges them. The next section shows why this needs a container with several ops.

# Structural Fusions

Operation / kernel fusion is the process of merging two kernels into one. The benefit of fusion is that the intermediate results do not need to be written to and read from HBM saving time and HBM bandwidth.

More details can be found in [StructuralFusions](./StructuralFusions.md).

## IR Design Choices

If we did not perform fusion at all, we would not need `mkf`. Each whole-tensor operation in `mkg` (`matmul`, `relu`, `rms_norm`, …) would simply map by name to a pre-written GPU kernel template with a hardcoded memory footprint, much like HazyResearch's megakernel or MPK.

The moment we want **composable fusion** — merging arbitrary producers and consumers so intermediate tensors stay in registers or SMEM instead of round-tripping through HBM — flat `mkg` ops are no longer enough. We cannot invent a new op name for every combination (`matmul_relu`, `matmul_bias_silu`, `rms_norm_matmul`, …). Instead, we need a multi-op container representing one fused GPU kernel: **`mkf.kernel`**. Its boundary explicitly defines the HBM contract: values entering and leaving `mkf.kernel` are `mkg.tensor`s that live in HBM, while values created and consumed inside its body are virtual tensors that stay on-chip.

Because we want `mkf` to stay **schedule-free**, we cannot write explicit `for` loops inside `mkf.kernel` — explicit loops lock in a nesting order, tiling, and mutable accumulators before fusion even runs. Instead, a kernel declares a **loop-free iteration space**: a multidimensional grid of named axes (`d0`, `d1`, `d2`, …). Some axes survive into the kernel's outputs (**free axes**, whose coordinates are completely independent and can later be split across SMs), while others are collapsed by reductions (**reduction axes**, which combine along an inner loop).

To connect the outside world (positional `mkg.tensor`s in HBM) to the inside world (named iteration axes), `mkf.kernel` carries two boundary attributes: **`in_accesses`** and **`out_accesses`**. Each access map is an ordered list assigning a kernel axis to each positional dimension of an input or output tensor — for example, `x: [d0, d2]`, `w: [d2, d1]`, `y: [d0, d1]`. Naming the axes and recording these ordered maps on the kernel header solves four problems at once:

1. It links dimensions across different tensors in the same kernel (`x`'s second dimension and `w`'s first dimension share axis `d2`, which is the axis `contract` reduces over).
2. It distinguishes transposes (`[d2, d1]` vs. `[d1, d2]`) and broadcasts (`[d0]` vs. `[d2]`, or pinned `0` for size-1 dimensions), allowing transposes and size-1 reshapes to fold into the kernel boundary at zero cost.
3. It lets the fusion pass align a producer's `out_access` with a consumer's `in_access` to verify legality and remap one kernel's local axis names into another's — without walking the body.
4. Downstream in `mks`, pairing these same access maps with tile sizes yields the exact HBM box footprints (`OutBox` and `InBox`) needed for dependency analysis and inter-SM event synchronization.

Notice that we do not store the extent (reach) of `d0`, `d1`, or `d2` in a separate attribute: pairing `in_accesses` and `out_accesses` with the outer `mkg.tensor` shapes already determines every axis's extent unambiguously (e.g., `x: [B, 4096]` with `[d0, d2]` fixes `d0 = B` and `d2 = 4096`), and the verifier ensures all tensors sharing an axis agree on its size.

Finally, we need a type for values _inside_ `mkf.kernel` — the on-chip values that flow between fused ops. We call this type **`mkf.field`**, because mathematically each value inside the body is a scalar field mapping points of the iteration space to scalar elements. Asking what members `mkf.field` must carry from first principles strips it down to the exact essentials:

- **Does it need `dtype`?** Yes — internal compute and accumulation precision (`f32`) often differs from HBM storage precision (`f16`), and every rounding boundary must be explicit.
- **Does it need `device`?** No — an entire `mkf.kernel` executes on a single device (`SingleDeviceInterface`), which is already declared on its outer `mkg.tensor` operands and results.
- **Does it need a numeric shape like `[B, 4096]`?** No — those extents are already owned by the kernel header, and raw numbers like `[4096, 4096]` or `[4096]` cannot tell an op _which_ axes (`d0`, `d1`, or `d2`) a value belongs to.
- **What it needs instead of a shape is the set of axes it varies along (`{d0, d2}`).** Knowing which axes each value depends on lets elementwise ops broadcast unambiguously by axis name (`{d0, d2} ∪ {d0}`) and, critically, lets a loop-free body distinguish values that live _inside_ a reduction loop (`{d0, d2}`, varying with `d2`) from values that live _after_ the reduction completes (`{d0, d1}`, where `d2` has been reduced away — telling `mks` that a fused `relu` belongs in the epilogue, not inside the `d2` loop).
- **And why is that axis collection an unordered set `{d0, d2}` rather than an ordered list `[d0, d2]`?** Because dimension order only has meaning at memory boundaries (`in_accesses`/`out_accesses` for HBM layout, and later `mks`/`mkgen` for loop order and SMEM tile layout). Inside a loop-free kernel body, every op matches axes by name, never by position — so keeping an order inside `mkf.field` would encode a distinction that no op or pass ever reads and would obstruct transpose folding.

Thus every piece of `mkf` lands in exactly one place: positional shapes and device live on outer `mkg.tensor`s, ordered tensor-to-axis mappings live on the `mkf.kernel` boundary (`in_accesses`/`out_accesses`), and interior `mkf.field`s carry only the unordered set of varying axes and their compute `dtype`.
