# Dialect `mkg`

`mkg` is Obelisk's **frontend whole-tensor graph IR**. It represents the tensor program (e.g. neural network computation) as a pure, typed, acyclic dataflow graph over immutable, always-ranked tensors.
It knows nothing about tiling, schedules, shared memory, warps, or persistent execution -- its sole responsibility is capturing exact mathematical intent, verifying shapes and device placement statically, hosting explicit algebraic rewrites, and serving as the outer program container for downstream dialects (`mkf`, `mks`).

## The HBM tensor `mkg.tensor`

`mkg.tensor` represents a tensor that is read from or written to HBM. `mkg.tensor` contains the shape of the tensor (possibly symbolic), the data type (`dtype`) of its elements, and device placement (e.g. `gpu:0`).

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

Below, whenever a component, like shape, `dtype` or device, is not informative to our discussion, we will skip it.

## The graph container `mkg.graph`

`mkg.graph` is the top-level compilation unit -- analogous to a function whose arguments and return values are all `mkg.tensor`s. Its textual syntax mirrors `builtin.func`:

```mlir
mkg.graph @<name>: builtin.function <(<in_ty_0>, ...) -> (<out_ty_0>, ...)> [attr_dict] {
  ^entry(<v0>: <in_ty_0>, ...):
    ...
    mkg.output (<r0>, ...)
}
```

`mkg.graph` is a Directed Acyclic Graph (DAG), where every SSA value must be defined before it's used (topological order).
This allows every pass to simply walk the graph from top-to-bottom without running cycle checks or topological sorts.

### Caller contract

The graph leaves its inputs as they are, with one exception, and every value returned in `mkg.output (...)` is guaranteed to be a fresh buffer that does not alias any input.
This is value semantics for the whole program boundary.

The exception is the KV cache. `mkg.cache_append` writes one row into a cache and leaves the other rows as they were.
As a pure value, the updated cache would be a whole new tensor, and every decode step would copy all rows to change one.
So a cache is an input that the op updates in place. To keep this safe, a cache must be an input of the graph, and no other op may read or update it. Attention reads the result of the append.

A model writes attention as separate operations: it slices queries, keys and values out of one product, normalizes and rotates them, appends to the caches and attends.
The first pass, `fuse_attention`, turns them into one `mkg.decode_attention`, because all but the last touch a single token and are not worth a Task.
[Design](../../../compiler/dialects/dialect-mkg/docs/Design.md) explains the decision.

The graph is isolated-from-above, meaning that no op inside the graph (at any nested depth) may reference an SSA value defined outside `mkg.graph`.
Everything the graph uses must enter through `^entry`'s arguments, making `mkg.graph` a completely self-contained compilation unit.

## Dual Role of `mkg.graph` and `mkg.tensor`

`mkg` is not discarded when lowering to `mkf` or `mks`. Instead, `mkg.graph` remains the outer program container and `mkg.tensor` remains the inter-kernel HBM value type, all the way from frontend construction through fusion (`mkf`) and scheduling (`mks`), until `mks -> mkt` lowers the graph into logical HBM buffers and persistent task families.

- **In `mkg`:** `mkg.graph` contains whole-tensor ops (`mkg.matmul`, `mkg.relu`, …).
- **In `mkf`:** `mkg.graph` contains `mkf.kernel` ops consuming and producing `mkg.tensor` values
  (and may temporarily mix `mkg` and `mkf` ops during incremental lowering).
- **In `mks`:** `mkg.graph` contains scheduled `mkf.kernel` ops (with `mks.schedule` attached) plus
  inter-kernel `mkg.tensor` edges over which box-footprint and static-event analysis run.

## Tensor operations

`mkg` defines unary and binary operations on `mkg.tensor`s.
Some are elementwise (e.g. relu or elementwise-add etc.) and others are not (e.g. sum, matrix multiplication, attention etc.).

Here are some examples of operations and how their IR looks like.
Examples of operations that simply change the type (in `mkg`) are casts and transposes.

```rust
let y = x.cast::<f64>().transpose();
```

```mlir
// %x: mkg.tensor<[128, 64], f32, gpu:0>

%v1 = mkg.cast(%x): (mkg.tensor<[128, 64], f32, gpu:0>) -> (mkg.tensor<[128, 64], f64, gpu:0>)
%y  = mkg.transpose(%v1): (mkg.tensor<[128, 64], f64, gpu:0>) -> (mkg.tensor<[64, 128], f64, gpu:0>)
```

Then for elementwise ops like:

```rust
let z = relu(x + y);
```

```mlir
// %x: mkg.tensor<[128, 64], f32, gpu:0>
// %y: mkg.tensor<[128, 64], f32, gpu:0>

%v1 = mkg.add(%x, %y): mkg.tensor<[128, 64], f32, gpu:0>
%z  = mkg.relu(%v1): mkg.tensor<[128, 64], f32, gpu:0>
```

For a non-elementwise operation, let's take as an example a matrix multiplication between two tensors:

```rust
let y = x @ w;
```

```mlir
// %x: mkg.tensor<[M, K], f32, gpu:0>
// %w: mkg.tensor<[K, N], f32, gpu:0>

%y = mkg.matmul(%x, %w): (mkg.tensor<[M, K], f32, gpu:0>, mkg.tensor<[K, N], f32, gpu:0>) -> (mkg.tensor<[M, N], f32, gpu:0>)
```

## Algebraic Rewrites

Some high-impact GPU optimizations rely on identities that are exact over $\mathbb{R}$ but change floating-point rounding or intermediate dynamic range (for example, pulling `InvRMS` past `MatMul` so `RMSNorm → MatMul` runs in 1 pass instead of 2).
Keeping those rewrites in `dialect-mkg` as **explicit, opt-in passes**:

1. Keeps `mkf` structural fusion 100% semantics-preserving.
2. Makes numerical tradeoffs visible, verifiable, and toggleable per model or dtype (`bf16` vs. `f16`).
3. Matches structural op properties (linearity, broadcast invariance) rather than brittle hardcoded pattern names like `"RMSNormMatMul"`.

You can find more details on the algebra and computation reasoning in [AlgebraicRewrites](./AlgebraicRewrites.md)
