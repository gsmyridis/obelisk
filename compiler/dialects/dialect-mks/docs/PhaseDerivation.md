# Demand-Driven Task Phase Derivation (`mks`)

The body of an `mkf.kernel` is a flat DAG of ops, without loops. A Task needs loops: some ops run before
the loop over a stream axis, some inside it, and some after it. This document explains how
`derive_phases` finds out which, given only the kernel and its `mks.schedule`.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). [`Design.md`](Design.md) §4 has the short
version, and [`src/analysis/phases.rs`](../src/analysis/phases.rs) is the implementation.

---

## 1. The Problem

A schedule splits the axes of a kernel in two:

```text
mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
```

Tiles of the `grid` axes go to different Tasks. The `stream` axes, from the outermost to the innermost,
become loops inside one Task. The questions are:

1. What runs once before the loop (**prologue**)?
2. How often must the Task walk over the stream axis, and which ops and inputs belong to each **pass**?
3. What runs **between** two passes?
4. What runs once after the last pass (**epilogue**)?

**Why not write these regions into `mkf`?** The same kernel has different phases under different schedules,
such as `stream = [d2]` and `stream = [d1, d2]`. Regions would put part of the schedule into the math, and
fusion would have to pick one for every op that it inlines.

**Why not a simpler rule?** Three come to mind, and each one is wrong:

- _"An op without a stream axis is in the epilogue."_ Constants such as `eps` have no stream axis, but must
  run before the loop. Values computed between two passes have none either.
- _"An op with a stream axis is in the innermost loop."_ With `stream = [d1, d2]`, `relu(acc)` has `d1`, but it
  must wait until the loop over `d2` has finished the sum `acc`.
- _"An op or input goes into the first pass in which it is ready."_ Weights that only pass 1 uses would be
  loaded in pass 0.

---

## 2. Passes and Phases

A **pass** over a stream axis `s` is one walk over all of its tiles. Each stream step loads a tile of the
inputs that the pass needs and computes on it. If the pass reduces `s`, each step adds to an accumulator.

One pass is not always enough. Take `RMSNorm → MatMul` over `d2`, without the rewrite that moves the
normalization behind the product:

1. `ss = sum over d2 of x^2`, then `inv = rsqrt(ss / 4096 + eps)`.
2. `nx = x * inv`, then `acc = sum over d2 of nx * w`.

Not even the first tile of `nx` can be computed before `ss` has seen all tiles of `x`. So pass 0 computes
`ss`, `inv` is computed between the passes, and pass 1 walks over `x` again.

A pass need not reduce anything. With `grid = [d0: 128], stream = [d1: 64]`, an elementwise `relu` has one
pass over `d1`, and each step writes one tile of the output.

```text
prologue ──► passes[0] ──► inter_pass[0] ──► passes[1] ──► ... ──► passes[P-1] ──► epilogue
```

The **reduction depth** of a value along `s` is the number of reductions over `s` on the way to it, where
the longest way counts. Together with the axes of an op it decides where the op runs:

| Phase | Runs | What is in it |
| --- | --- | --- |
| Prologue | Once, before pass 0 | Ops without `s` at depth 0, such as constants |
| Pass `p` | Once per tile of `s` | Reductions of `s` at depth `p + 1`, streamed outputs at depth `p`, and the ops with `s` that these need |
| Between pass `p` and `p + 1` | Once | Ops without `s` at depth `p + 1` that a later pass needs, such as `rsqrt` above |
| Epilogue | Once, after the last pass | The other ops without `s`, such as the final cast and activation |

An op that feeds only the output waits for the epilogue even if an earlier pass would have been enough.

### Several stream axes

`stream = [s0, s1, ...]` is ordered: `s0` is the outermost loop. The order matters, because it decides what is
reused and what stays live:

```text
grid = [d0: 128], stream = [d1: 128, d2: 64]    grid = [d0: 128], stream = [d2: 64, d1: 128]

for n in d1:                                    for k in d2:
  acc = 0                                         load a[m, k]                // reused for every n
  for k in d2:                                    for n in d1:
    acc += a[m, k] @ b[k, n]                        acc[n] += a[m, k] @ b[k, n]
  out[m, n] = relu(acc)                         for n in d1:                  // every acc[n] stays live
                                                  out[m, n] = relu(acc[n])
```

So the result is a tree. Each phase is either a flat list of ops, or passes over the next inner axis with
phases of their own:

```text
PhaseBody
├── Flat(ops)                                 // no stream axis is left
└── Stream(StreamPhases)
      ├── axis:       AxisId
      ├── prologue:   PhaseBody
      ├── passes:     Vec<StreamPass>
      │     ├── demanded_inputs               // indices of the kernel inputs that the pass loads
      │     └── body: PhaseBody               // what one stream step runs
      ├── inter_pass: Vec<PhaseBody>          // one fewer than passes
      └── epilogue:   PhaseBody
```

---

## 3. Working Backward from Demand

The derivation starts from what a pass must produce and follows operands backward. Compilers call this
as-late-as-possible (ALAP) scheduling. The opposite, as soon as possible (ASAP), walks forward and runs
everything once it is ready:

```text
ASAP, forward from the inputs                   ALAP, backward from the results
  x is ready ──► pass 0                           pass 0 computes ss ◄── xs ◄── x
  w is ready ──► pass 0, but only                 pass 1 computes acc ◄── nx ◄── x
                 pass 1 uses it                                        ◄── w
```

Working backward has these consequences:

- **No early loads.** `w` appears only in pass 1.
- **Reuse is visible.** `PhaseBody::pass_count(i)` is the number of passes over one stream axis that load
  input `i`: 2 for `x`, 1 for `w`, and 0 for an input without a stream axis. Rule S5 allows `reuse` only for
  inputs with at least 2. For nested axes it is the maximum over the axes, not the product.
- **Recomputing instead of keeping.** An elementwise op with `s` that two passes need runs in both. Keeping
  its result would take SMEM for all tiles of `s`.
- **No dead ops.** An op that `mkf.yield` does not depend on appears in no phase.

---

## 4. The Algorithm

`derive_body` sorts a list of ops into the phases that compute given `outputs`. At the top these are all ops
of the kernel and the operands of `mkf.yield`. It handles one stream axis `s` and calls itself for the inner
ones.

1. **Drop dead ops.** Keep what `outputs` depend on, in the original order. Without a stream axis left, the
   result is `Flat`.
2. **Reduction depth.** Walk forward. Inputs have depth 0. The depth of an op is the maximum over its
   operands, plus one if the op reduces `s`.
3. **What each pass is for.** A reduction of `s` at depth `d` runs in pass `d - 1`. An output with `s` at depth
   `d` is written in pass `d`. If there are no reductions and no such outputs, nothing here has `s`:
   continue with the next axis.
4. **Fill the passes.** For each pass, walk backward from its reductions and outputs. Stop at a value
   without `s` and without any inner stream axis, since it does not change during the pass. Stop at a
   reduction of `s` from an earlier pass, whose result is ready. Inputs that the walk reaches are the
   `demanded_inputs` of the pass.
5. **Sort the rest.** Ops in no pass go to the prologue, between two passes, or to the epilogue, by the
   table in §2.
6. **Go inward.** Each phase and each pass body goes through the same steps with the inner stream axes. Its
   outputs are the values that something outside of it reads. If a phase needs a value with an inner axis
   that a pass has claimed, it computes the value again, because tiles of an inner axis are not kept from one
   phase to the next.

---

## 5. Worked Examples

### Example 1: `MatMul → ReLU`, one pass

```text
r = mkf.kernel (x, w1) [
  in_accesses:  mkf.accesses [[d0, d2], [d2, d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule:     mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64]>
] {
  ^body(a: mkf.field <{d0, d2}, f16>,     // in 0
        b: mkf.field <{d1, d2}, f16>):    // in 1
    acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>  // depth 1
    f16 = mkf.cast (acc)                  : mkf.field <{d0, d1}, f16>  // depth 1
    rel = mkf.relu (f16)                  : mkf.field <{d0, d1}, f16>  // depth 1
    mkf.yield (rel)
}
```

`acc` reduces `d2` at depth 1, so there is one pass, and it needs `a` and `b`. `f16` and `rel` have no `d2` and no
later pass needs them.

```text
Stream(d2)
  prologue:  Flat([])
  passes[0]: demanded_inputs = {0, 1}, body = Flat([acc])
  epilogue:  Flat([f16, rel])
```

### Example 2: `RMSNorm → MatMul + bias`, two passes

```text
y = mkf.kernel (x, w, bias) [
  in_accesses:  mkf.accesses [[d0, d2], [d2, d1], [d1]],
  out_accesses: mkf.accesses [[d0, d1]],
  schedule:     mks.schedule <
    grid   = [d0: 128, d1: 128],
    stream = [d2: 64],
    reuse  = { in 0: reload }
  >
] {
  ^body(x:    mkf.field <{d0, d2}, f16>,    // in 0
        w:    mkf.field <{d1, d2}, f16>,    // in 1
        bias: mkf.field <{d1}, f16>):       // in 2
    scale  = mkf.const 0.000244               : mkf.field <{}, f16>       // depth 0
    xs     = mkf.mul (x, scale)               : mkf.field <{d0, d2}, f16> // depth 0, has d2
    ss     = mkf.contract (xs, x) reduce {d2} : mkf.field <{d0}, f32>     // depth 1
    ss_f16 = mkf.cast (ss)                    : mkf.field <{d0}, f16>     // depth 1
    inv    = mkf.rsqrt (ss_f16)               : mkf.field <{d0}, f16>     // depth 1
    nx     = mkf.mul (x, inv)                 : mkf.field <{d0, d2}, f16> // depth 1, has d2
    acc    = mkf.contract (nx, w) reduce {d2} : mkf.field <{d0, d1}, f32> // depth 2
    acc16  = mkf.cast (acc)                   : mkf.field <{d0, d1}, f16> // depth 2
    out    = mkf.add (acc16, bias)            : mkf.field <{d0, d1}, f16> // depth 2
    mkf.yield (out)
}
```

- `ss` has depth 1 and belongs to pass 0, `acc` has depth 2 and belongs to pass 1.
- Pass 0, backward from `ss`: `xs` and `x`. The walk stops at `scale`, which has no `d2`, and never sees `w`.
- Pass 1, backward from `acc`: `nx`, `w` and `x`. The walk stops at `inv`.
- `ss_f16` and `inv` have depth 1 and pass 1 needs them, so they run between the passes.
- `bias` has no stream axis, so no pass loads it.

```text
Stream(d2)
  prologue:      Flat([scale])
  passes[0]:     demanded_inputs = {0},    body = Flat([xs, ss])
  inter_pass[0]: Flat([ss_f16, inv])
  passes[1]:     demanded_inputs = {0, 1}, body = Flat([nx, acc])
  epilogue:      Flat([acc16, out])

pass_count: 2 for x, 1 for w, 0 for bias
```

### Example 3: a streamed free axis without a reduction

```text
schedule: mks.schedule <grid = [d0: 128], stream = [d1: 64]>

^body(x: mkf.field <{d0, d1}, f16>):
  rel = mkf.relu (x) : mkf.field <{d0, d1}, f16>
  mkf.yield (rel)
```

The output `rel` has `d1` and depth 0, so it is written in pass 0.

```text
Stream(d1)
  prologue:  Flat([])
  passes[0]: demanded_inputs = {0}, body = Flat([rel])
  epilogue:  Flat([])
```

### Example 4: nested stream axes

Take the kernel of Example 1 with `grid = [d0: 128], stream = [d1: 128, d2: 64]`.

For `d1`, nothing reduces it, but the output `rel` has it. So there is one pass, and everything is in it. For
`d2`, inside that pass, `acc` is the reduction, and `f16` and `rel` form the epilogue. They run once per tile
of `d1`.

```text
Stream(d1)
  passes[0]: demanded_inputs = {0, 1}
    Stream(d2)
      passes[0]: demanded_inputs = {0, 1}, body = Flat([acc])
      epilogue:  Flat([f16, rel])
```

Now add a reduction that does not depend on `d1`:

```text
ss  = mkf.contract (a, a) reduce {d2} : mkf.field <{d0}, f32>
acc = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>
out = mkf.mul (acc, ss)               : mkf.field <{d0, d1}, f32>
mkf.yield (out)
```

At the level of `d1`, the backward walk from `out` stops at `ss`, which has neither `d1` nor `d2`. It has depth 0
along `d1`, so it goes to the prologue, and there it gets a loop over `d2` of its own. `ss` is computed once and
not again for every tile of `d1`:

```text
Stream(d1)
  prologue:
    Stream(d2)
      passes[0]: demanded_inputs = {0}, body = Flat([ss])
  passes[0]: demanded_inputs = {0, 1}
    Stream(d2)
      passes[0]: demanded_inputs = {0, 1}, body = Flat([acc])
      epilogue:  Flat([out])
```
