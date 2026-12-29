# Fusion rules (`mkf`)

Fusion puts two ops into one kernel, so that the value between them is never written to HBM. This file
states which fusions `mkf` performs, under what conditions, and why. The code is in
[`passes/fuse/`](../src/passes/fuse/mod.rs): `rules.rs` holds one function per rule, and `rewrite.rs` the
rewrite that all rules share.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md), the IR in [`Design.md`](Design.md), and
"Criterion N" refers to [`CLAUDE.md`](../../../../CLAUDE.md).

| Rule                  | Producer            | Consumer                    | Saves                              |
| --------------------- | ------------------- | --------------------------- | ---------------------------------- |
| SF1, epilogue         | any                 | elementwise, no new axis    | writing and rereading the result   |
| SF2, prologue         | elementwise         | any                         | writing and rereading the operand  |
| SF3, shared stream    | reduces over `k`    | reduces over the same `k`   | that, and a second pass over an input |

## Where fusion runs

1. **Lowering** (`lower_graph`) turns each `mkg` op into a kernel and folds views (see below).
2. **Fusion** (`fuse_graph`) applies SF1 to SF3, and copies producers with several users.
3. **Scheduling** (`mks`) attaches a schedule to each kernel.

Fusion needs lowering first, because `mkf.kernel` is the op that can hold several ops. It runs before
scheduling, because a fused kernel gets one schedule.

## Principles

- **Structure, not identity.** A rule asks for `ElementwiseOpInterface` or `ReduceOpInterface` and never
  for `relu` or `add`. A new elementwise op needs no new rule.
- **No named patterns.** There is no rule "a matmul followed by an add becomes a matmul-add".
- **No change to the math.** Fusion never moves an op past a cast or another op. Rewrites that do belong
  in `mkg` ([`AlgebraicRewrites.md`](../../dialect-mkg/docs/AlgebraicRewrites.md)).
- **Predictable.** The rules are applied in a fixed order until none applies.

## Conditions common to all rules

- **The producer has one result, with one use.** Nothing between the two kernels can then depend on the
  producer, so the fused kernel can stand where the consumer stood and no cycle can arise.
- **Both kernels are on one device.**

### Several users

If a producer has several users, each of them gets its own copy when all of this holds:

- One of the rules fuses each user with the producer.
- Each user already reads every operand of the producer, so the copies add no traffic to HBM.
- The producer has no contraction. A repeated contraction costs as many FLOPs as a whole matmul, and
  anything else only a few per element read.

This is the case for the scale of an RMSNorm in front of a mixture of experts: the router and the experts
both stream `x`, and both need its sum of squares. With a copy in each, the sum needs no Task, no buffer
and no Event that the others wait for.

The other way to share a value, a fused kernel with a second output, is not implemented.

Ops that nobody reads are removed first. A dead reader would otherwise count as a use.

## The shared rewrite

The rules only decide how the axes of the two kernels correspond. The rewrite is always the same:

1. Compare how the producer writes the shared tensor with how the consumer reads it. Axes at the same
   dimension correspond: from `[d0, d1]` written and `[d2, d0]` read follows `d2 → d0` and `d0 → d1` for
   the consumer. A pinned `0` must meet a pinned `0`, since it corresponds to no axis.
2. Rename the axes of one kernel to those of the other. Every axis it uses must have a counterpart.
   If one has none, the rule does not apply.
3. Build a kernel with the operands of both, and the body of the producer followed by that of the
   consumer. What the producer yielded replaces the consumer's argument. An operand that both read
   through the same access map appears once.

## SF1: epilogue

**Problem.** An elementwise op behind a reduction would read the whole result back from HBM to apply a
trivial function.

**Applies when** the consumer is elementwise and every axis it uses is an axis of the shared tensor. With
one more axis, say `H` in `add (e[H, B, N], h[B, N])`, the fused kernel would repeat the reduction for
every `H`.

```text
h = kernel (x, w) [in [[d0, d2], [d2, d1]], out [[d0, d1]]] { contract; cast }
r = kernel (h)    [in [[d0, d1]],           out [[d0, d1]]] { relu }

r = kernel (x, w) [in [[d0, d2], [d2, d1]], out [[d0, d1]]] { contract; cast; relu }
```

`h` is now a virtual tensor, and `relu` runs in the epilogue of a Task.

## SF2: prologue

**Problem.** An elementwise op in front of a reduction, such as `x * gamma` before a matmul, would write a
whole `[B, K]` tensor to HBM to apply a small vector.

**Applies when** the producer is elementwise and the axes correspond.

If the consumer has more axes than the producer, the producer's ops run again along those, for each tile
that reads the element. This costs a few operations per element and saves the traffic. All elementwise ops
so far are cheap, so there is no cost test.

## SF3: shared stream

**Problem.** An RMSNorm reduces `x` over `k`, and the matmul behind it, after rewrite AR1, reduces the same
`x` over the same `k`. Two kernels would each load `x`.

**Applies when**

- one kernel reads the result of the other, and both read a common input;
- the axes that the producer reduces correspond, through that input, to axes that the consumer reduces.
  Otherwise the fused kernel would have to stream an axis and write it at once;
- the shared result does not feed a reduction of the consumer.

The last condition keeps dependent reductions apart. If the second sum needs the finished first one, one
kernel would read its input twice. It is also why **two matmuls in sequence never fuse**: a free axis of
the first is the reduction axis of the second, so each Task of the second needs tiles from several Tasks
of the first. That value has to cross between SMs, through HBM.

Two kernels that share an input without an edge between them are not fused.

**A case left for later:** dependent reductions over the same free axes, such as an RMSNorm in which the
sum scales `x` again, could share a kernel that makes two passes. This would pay off when the second
kernel has no wide free axis of its own. If it has one, as a matmul has `N`, every tile along it would
repeat the first pass.

## Order

SF1 comes before SF2, so an elementwise op between two reductions joins the one that feeds it. There it
runs once per element. In the prologue of the other it would run again for every tile that reads the
element. A rule runs only when no earlier one applies anywhere.

## Views

`mkg.broadcast`, `mkg.transpose` and `mkg.const` compute nothing. They are not fused but folded, while
`mkg` is lowered ([`passes/lower/views.rs`](../src/passes/lower/views.rs)):

- **In front of an elementwise op**, a view gets no kernel. The op's kernel reads the operand of the view,
  with an access map to match: `[d2]` for a gain, `[d0]` for a scale per row, `[d1, d0]` for a transpose. A
  constant becomes an `mkf.const` in the body.
- **In front of a matmul or a reduction**, a transpose gets no kernel either, because it only reorders the
  access map of the operand.
- **A transpose that a structured op reads**, or that is a result of the graph, becomes a kernel whose body
  only yields its argument. Such a kernel is elementwise, so SF1 or SF2 can fuse it.
- **A broadcast or a constant** that anything but an elementwise op reads is an error
  (`LowerErr::UnsupportedOp`).

This holds however many readers a view has. Fusion could not do the same for a transpose, because a producer
with several readers is not fused, and the transposed tensor would be written to HBM.

A general reshape cannot be an access map: its indices are quotients and remainders, and the part of a
tensor that a Task reads would no longer be a box. There is no such op yet.
