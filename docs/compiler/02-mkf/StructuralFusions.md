# Structural Fusions

Operation / kernel fusion is the process of merging two kernels into one. The benefit of fusion is that the intermediate results do not need to be written to and read from HBM saving time and HBM bandwidth.

The fusions follow three rules, SF1 to SF3, which look at the structure of the two kernels and not at the names of their ops.
[FusionRules](../../../compiler/dialects/dialect-mkf/docs/FusionRules.md) states their exact conditions.
Views such as a transpose compute nothing, so they disappear earlier, while `mkg` is lowered to `mkf`.

### View Folding

```rust
let z = relu(x.transpose());
```

The IRs of each operation are

```mlir
%y = mkf.kernel (%x) [
    in_accesses:  [[d0, d1]],
    out_accesses: [[d1, d0]]
] : (mkg.tensor<[1024, 2048]>) -> (mkg.tensor<[2048, 1024]>) {
  ^body(%u: mkf.field<{d0, d1}>):
    mkf.yield (%u)
}

%z = mkf.kernel (%y) [
    in_accesses:  [[d0, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[2048, 1024]>) -> (mkg.tensor<[2048, 1024]>) {
  ^body(%u: mkf.field<{d0, d1}>):
    %v = mkf.relu (%u) : mkf.field<{d0, d1}>
    mkf.yield (%v)
}
```

Folding the transpose would result in:

```mlir
%z = mkf.kernel (%x) [
    in_accesses:  [[d0, d1]],
    out_accesses: [[d1, d0]]
] : (mkg.tensor<[1024, 2048]>) -> (mkg.tensor<[2048, 1024]>) {
  ^body(%u: mkf.field<{d0, d1}>):
    %v = mkf.relu (%u) : mkf.field<{d0, d1}>
    mkf.yield (%v)
}
```

### SF1: Epilogue Fusion

**Problem**: An elementwise op after a reduction would read the whole result back from HBM just to apply a trivial function. A prime example is:

```rust
let y = relu(matmul(x, w));
```

```mlir
%h = mkf.kernel (%x, %w) [
    in_accesses:  [[d0, d2], [d2, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f16, gpu:0>, mkg.tensor<[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor<[B, 4096], f16, gpu:0>) {
  ^body(%a: mkf.field<{d0, d2}, f16>, %b: mkf.field<{d1, d2}, f16>):
    %v0 = mkf.contract (%a, %b) reduce {d2} : (mkf.field<{d0, d2}, f16>, mkf.field<{d1, d2}, f16>) -> (mkf.field<{d0, d1}, f32>)
    %v1 = mkf.cast (%v0) : (mkf.field<{d0, d1}, f32>) -> (mkf.field<{d0, d1}, f16>)
    mkf.yield (%v1)
}

%y = mkf.kernel (%h) [
    in_accesses:  [[d0, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f16, gpu:0>) -> (mkg.tensor<[B, 4096], f16, gpu:0>) {
  ^body(%u: mkf.field<{d0, d1}, f16>):
    %v = mkf.relu (%u) : mkf.field<{d0, d1}, f16>
    mkf.yield (%v)
}
```

After the fusion, the IR is:

```mlir
%y = mkf.kernel (%x, %w) [
    in_accesses:  [[d0, d2], [d2, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f16, gpu:0>, mkg.tensor<[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor<[B, 4096], f16, gpu:0>) {
  ^body(%a: mkf.field<{d0, d2}, f16>, %b: mkf.field<{d1, d2}, f16>):
    %v0 = mkf.contract (%a, %b) reduce {d2} : (mkf.field<{d0, d2}, f16>, mkf.field<{d1, d2}, f16>) -> (mkf.field<{d0, d1}, f32>)
    %v1 = mkf.cast (%v0) : (mkf.field<{d0, d1}, f32>) -> (mkf.field<{d0, d1}, f16>)
    %v2 = mkf.relu (%v1) : mkf.field<{d0, d1}, f16>
    mkf.yield (%v2)
}
```

This fusion could be performed even when the first kernel outputs multiple tensors.

### SF2: Prologue Fusion

Suppose `x` has shape `[B, 4096]`, `gamma` has shape `[4096]`, and `W` has shape `[4096, 4096]`, and we compute:

```rust
let y = matmul(x * gamma, W);
```

In `mkg`, binary ops are strictly same-shape, so the frontend inserts an explicit `mkg.broadcast`:

```mlir
%g_b = mkg.broadcast (%gamma) [dims = [1]] : mkg.tensor<[4096], f16, gpu:0> -> mkg.tensor<[B, 4096], f16, gpu:0>
%s   = mkg.mul (%x, %g_b)                  : mkg.tensor<[B, 4096], f16, gpu:0>
%y   = mkg.matmul (%s, %w)                 : (mkg.tensor<[B, 4096], f16, gpu:0>, mkg.tensor<[4096, 4096], f16, gpu:0>) -> (mkg.tensor<[B, 4096], f16, gpu:0>)
```

Unfused, this runs three kernels and wastes huge HBM bandwidth: `broadcast` replicates an 8 KB vector `B` times into HBM, and `mul` writes another full `[B, 4096]` tensor to HBM before `matmul` reads it back.

In `mkf`, two steps collapse all three kernels into one:

1. **Broadcast folding:** `broadcast` folds into `mul`, replacing `%g_b` (`[d0, d1]`) with `%gamma` (`[d1]`). Because `mkf.mul` broadcasts natively by axis-set union (`{d0, d1} ∪ {d1} = {d0, d1}`), `mkf.broadcast` disappears completely.
2. **Prologue (mainloop) fusion:** aligning `mul`'s `out_access [d0, d1]` with `matmul`'s `in_access [d0, d2]` remaps `d1 → d2`, pulling `mkf.mul` into the `d2` reduction loop right before `mkf.contract`:

```mlir
%y = mkf.kernel (%x, %gamma, %w) [
    in_accesses:  [[d0, d2], [d2], [d2, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f16, gpu:0>, mkg.tensor<[4096], f16, gpu:0>, mkg.tensor<[4096, 4096], f16, gpu:0>)
    -> (mkg.tensor<[B, 4096], f16, gpu:0>) {
  ^body(%xf: mkf.field<{d0, d2}, f16>, %g: mkf.field<{d2}, f16>, %b: mkf.field<{d1, d2}, f16>):
    %s = mkf.mul (%xf, %g) : (mkf.field<{d0, d2}, f16>, mkf.field<{d2}, f16>) -> (mkf.field<{d0, d2}, f16>)
    %h = mkf.contract (%s, %b) reduce {d2} : (mkf.field<{d0, d2}, f16>, mkf.field<{d1, d2}, f16>) -> (mkf.field<{d0, d1}, f32>)
    %o = mkf.cast (%h) : (mkf.field<{d0, d1}, f32>) -> (mkf.field<{d0, d1}, f16>)
    mkf.yield (%o)
}
```

Because `%s` carries `d2`, `mks` schedules `mkf.mul` inside the `d2` stream loop (scaling each tile of `x` on the fly as it is loaded). Even though this recomputes `x * gamma` across each output column tile along `d1`, one register multiply is vastly cheaper than two full `[B, 4096]` HBM round-trips — separating structural **legality** (elementwise producer) from cost **policy** (recomputation vs. HBM traffic).

### SF3: Shared-Stream Fusion

SF1 and SF2 put an elementwise op next to a reduction. SF3 fuses two kernels that both reduce.

**Problem**: A normalization in front of a matmul reads the same tensor as the matmul. Suppose `x` has shape `[B, 4096]`, and we compute:

```rust
let r = rsqrt(sum(x * x, dim = 1)); // one scale per row
let y = matmul(x, W) * r;
```

After SF1 and SF2, two kernels are left. The first streams `x` along its second dimension to get `r`. The second streams `x` along the same dimension to get the product, and applies `r` in its epilogue:

```mlir
%r = mkf.kernel (%x) [
    in_accesses:  [[d0, d1]],
    out_accesses: [[d0]]
] { mul; reduce {d1}; rsqrt }

%y = mkf.kernel (%x, %w, %r) [
    in_accesses:  [[d0, d2], [d2, d1], [d0]],
    out_accesses: [[d0, d1]]
] { contract {d2}; mul }
```

Both load all of `x`, and the second has to wait for the first. But a loop that has a tile of `x` in SMEM can feed two sums at once. Reading `x` as `[d0, d1]` in one kernel and as `[d0, d2]` in the other shows that `d1` of the first is `d2` of the second, so the two loops are the same loop:

```mlir
%y = mkf.kernel (%x, %w) [
    in_accesses:  [[d0, d2], [d2, d1]],
    out_accesses: [[d0, d1]]
] : (mkg.tensor<[B, 4096], f32, gpu:0>, mkg.tensor<[4096, 4096], f32, gpu:0>)
    -> (mkg.tensor<[B, 4096], f32, gpu:0>) {
  ^body(%a: mkf.field<{d0, d2}, f32>, %b: mkf.field<{d1, d2}, f32>):
    %sq = mkf.mul (%a, %a) : mkf.field<{d0, d2}, f32>
    %ss = mkf.reduce <add> (%sq) reduce {d2} : mkf.field<{d0}, f32>
    %h  = mkf.contract (%a, %b) reduce {d2} : mkf.field<{d0, d1}, f32>
    %r  = mkf.rsqrt (%ss) : mkf.field<{d0}, f32>
    %o  = mkf.mul (%h, %r) : mkf.field<{d0, d1}, f32>
    mkf.yield (%o)
}
```

The fusion is only legal because `r` is used after both sums are complete. In `matmul(x * r, W)` the second sum needs the finished first one, so one kernel would have to stream `x` twice. The rewrite from that form to the one above changes how results are rounded, so it is not part of fusion but an explicit rewrite in `mkg`.

For the same reason, two matmuls in sequence never fuse: every element of the second needs a whole row of the first.

### Several readers

A mixture of experts normalizes its input once and uses it twice: the router reads it, and so do the experts. After the rewrite above, the scale `r` has two readers, and a kernel can only be fused into one.

So each reader gets a copy of the kernel that computes `r`. That is worth it because both readers stream `x` anyway: a copy adds a multiplication and an addition per element that is already in SMEM, and saves a kernel, its buffer and a wait. A kernel with a matrix product is never copied, nor one that reads something that its readers do not.
