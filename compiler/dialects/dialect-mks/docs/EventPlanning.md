# Dependency Analysis & Cross-SM Event Planning (`mks`)

Kernels of a megakernel run at the same time on different SMs, without barriers. If one kernel writes a
tensor and another reads it, something must keep each read behind the writes that it depends on. That is
the job of **Events**: counters that producer Tasks advance and consumer Tasks wait on.

This document derives which Events a scheduled graph needs and how many signals each one takes. The task
graph with Events follows MPK (_"MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs"_,
arXiv:2512.22219). The difference is that we compute the Events in closed form, so they are known at
compile time for every value of a symbolic size such as `B`.

Terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). [`Design.md`](Design.md) §5 has the rules in
short, [`TileSelection.md`](TileSelection.md) §4 discusses when to wait per stream step, and
[`src/analysis/events.rs`](../src/analysis/events.rs) is the implementation.

---

## 1. Footprints and Dependencies

A **gated edge** is a tensor that kernel $P$ writes and kernel $C$ reads. Inputs of the graph, such as
weights, are in HBM from the start. They need no Events.

Let $t_1$ be a Task of $P$ and $t_2$ a **waiting point** of $C$: a Task under `wait = task`, or one stream step
of a Task under `wait = stream_step`. An access map uses each axis at most once, so what $t_1$ writes and
what $t_2$ reads are axis-aligned boxes: products of one interval per tensor dimension. For a dimension with
extent $E$, [`producer_footprint` and `consumer_footprint`](../src/analysis/footprint.rs) sort the
interval into one of two patterns:

| Side | The dimension is indexed by | `wait` | `DimAccessPattern` | Interval |
| --- | --- | --- | --- | --- |
| Producer | a grid axis with tile $T_p$ | | `Tiled(T_p)` | $[p T_p,\; \min((p+1) T_p, E))$ |
| Producer | a stream axis or a pinned zero | | `Untiled` | $[0, E)$: a Task signals after its last step |
| Consumer | a grid axis with tile $T_c$ | any | `Tiled(T_c)` | $[c T_c,\; \min((c+1) T_c, E))$ |
| Consumer | a stream axis with tile $T_c$ | `stream_step` | `Tiled(T_c)` | $[k T_c,\; \min((k+1) T_c, E))$ at step $k$ |
| Consumer | a stream axis | `task` | `Untiled` | $[0, E)$: one wait covers all steps |
| Consumer | a pinned zero | any | `Untiled` | $[0, 1)$, the whole dimension of size 1 |

A structured op reports the same patterns through `StructuredOpInterface`.

$t_2$ depends on $t_1$ if the two boxes overlap, and boxes overlap if their intervals overlap in every
dimension.

For an Event $e$, call the producer Tasks that signal it $\text{InTasks}(e)$ and the waiting points that
wait on it $\text{OutTasks}(e)$. Its **trigger count** is $|\text{InTasks}(e)|$: the number of signals after
which the waiting points may go on.

---

## 2. From Pairs of Tasks to a Grid of Events

### Enumerating pairs, as MPK does

MPK creates one Event for every pair $(t_1, t_2)$ that overlaps, and then merges Events in two ways:

- **Predecessor-set fusion** merges Events with the same $\text{InTasks}$. They always fire together.
- **Successor-set fusion** merges Events with the same $\text{OutTasks}$. The same waiting points need all of
  them, so one Event with the sum of the trigger counts does the same.

Take one row `ti` of `MatMul1 → MatMul2` with 32 producer tiles, 32 consumer Tasks and `wait = task`:

```text
Pairs:                    32 × 32 = 1,024 Events per row    P_p ──► e_{p,c} ──► C_c
Predecessor-set fusion:   32 Events per row                 P_p ──► e_p ──► {C_0, ..., C_31}
Successor-set fusion:     1 Event per row                   {P_0, ..., P_31} ──► e (32 signals) ──► {C_0, ..., C_31}
```

### Computing the merged Events directly

Enumerating pairs needs concrete shapes, and there is no list of Tasks for a symbolic `B`. We ask for less
freedom instead:

> **One Event per edge and point.** For each gated edge, every producer Task signals exactly one Event and
> every waiting point waits for exactly one. The trigger count is a constant for every value of the
> symbolic sizes.

This holds if, along each tensor dimension, no producer tile and no consumer tile crosses from one Event
into the next. `align_dim` finds the finest such division of each dimension by itself: its **Event span**,
which is either a number of elements or the whole dimension. The Events of the edge form a grid with one
axis per tensor dimension, and the trigger count of an Event is the product over the dimensions. The cost
is proportional to the rank of the tensor, not to the number of Tasks.

Under `wait = stream_step`, every stream step is a waiting point of its own. In the example above, each
row then has 32 Events with trigger count 1, and a consumer Task can start as soon as the first tile of the row
is there.

---

## 3. Per-Dimension Alignment Rules (`align_dim`)

| Case | Producer | Consumer | Extent | `EventSpan` | `DimTriggerCount` |
| --- | --- | --- | --- | --- | --- |
| **1** | `Untiled` | any | any | `WholeDim` | `Uniform(1)` |
| **2** | `Tiled(T_p)` | `Tiled(T_c)`, $T_c$ divides $T_p$ | any | `Tiled(T_p)` | `Uniform(1)` |
| **3a** | `Tiled(T_p)` | `Untiled` | static $N$ | `WholeDim` | `Uniform(ceil(N / T_p))` |
| **3b** | `Tiled(T_p)` | `Tiled(T_c)`, $T_c$ does not divide $T_p$ | static $N$ | `Tiled(G)` with $G = \text{lcm}(T_p, T_c)$, or `WholeDim` if $G \ge N$ | `Uniform(G / T_p)` or `WithTail` |
| **4** | `Tiled(T_p)` | `Untiled` | symbolic | rejected: `SymbolicFanIn` | |
| **5** | `Tiled(T_p)` | `Tiled(T_c)`, $T_c$ does not divide $T_p$ | symbolic | rejected: `MisalignedSymbolicDim` | |

![1D Cross-SM Event Alignment Rules](../../../../docs/assets/EventAlignmentCases.png)

### Case 2: the consumer's tile divides the producer's

```text
Producer (T_p = 128): |────── P0 (0..128) ──────|────── P1 (128..256) ──────|── P2 (partial) ──|
Consumer (T_c = 64):  |── C0 ──|── C1 ──────────|── C2 ──|── C3 ────────────|── C4 ──|
Events   (G = 128):   |────── E0, 1 signal ─────|────── E1, 1 signal ───────|── E2, 1 signal ──|
```

Every consumer tile lies inside one producer tile: tile `c` waits for Event `c // m`, where
$m = T_p / T_c$. Each Event has one producer, also in the partial last span, so the trigger count is 1 for
every extent.

### Case 3b: tiles that cross each other

If $T_c$ does not divide $T_p$, a consumer tile can overlap several producer tiles. Blocks of
$G = \text{lcm}(T_p, T_c)$ elements hold whole tiles of both, so each block becomes one Event with $G / T_p$
producers.

If $G$ does not divide $N$, the last block is partial and may have fewer producers. For $T_p = 64$,
$T_c = 128$ and $N = 320$:

```text
Producer (T_p = 64): |  P0  |  P1  |  P2  |  P3  |  P4  |
                     0     64    128    192    256    320
Events   (G = 128):  |───── E0 ────|───── E1 ────|─ E2 ─|
Signals:                   2              2          1
```

$$\text{interior} = \frac{G}{T_p} = 2, \qquad \text{tail} = \left\lceil \frac{N}{T_p} \right\rceil - \left\lfloor \frac{N}{G} \right\rfloor \cdot \frac{G}{T_p} = 5 - 2 \cdot 2 = 1$$

With a trigger count of 2 everywhere, the consumers of `E2` would wait forever for a sixth producer tile that
does not exist. `WithTail { interior: 2, tail: 1 }` gives the last Event its own count.

### Cases 4 and 5: counts that depend on a symbol

- **`SymbolicFanIn`:** if the consumer reads all of `B`, its Event needs $\lceil B / T_p \rceil$ signals.
- **`MisalignedSymbolicDim`:** with $T_p = 64$ and $T_c = 128$, the last Event needs 1 signal if `B = 320` and
  2 if `B = 384`.

Both are rejected. Criterion 5 in [`CLAUDE.md`](../../../../CLAUDE.md) asks for trigger counts that are
constant for all sizes.

---

## 4. What the One-Event Rule Costs

| | MPK | Obelisk |
| --- | --- | --- |
| Within one edge | Lists all overlapping pairs of Tasks, then merges Events | Computes the merged Events in closed form |
| Symbolic batch size | Needs a concrete list of Tasks | Trigger counts hold for all $B \ge 1$ |
| Waiting inside a Task | Whole Tasks only | Per Task or per stream step |
| Across edges | Merges Events of different consumers or producers | One grid of Events per edge |

![MPK vs. Obelisk with tiles that divide each other](../../../../docs/assets/MPKvsObelisk_Aligned.png)

![MPK vs. Obelisk with tiles that cross](../../../../docs/assets/MPKvsObelisk_NonPow2.png)

### Tradeoff on Straddling Tiles: False Waiting vs. Multi-Event Polling

If one of the two tile sizes divides the other, which is true for all powers of two, both approaches give
the same Events for an edge, and nobody waits for a tile that it does not read.

With tiles such as 64 and 96, neither divides the other, and there is a choice:

- **One Event per `lcm` block (ours).** Every wait polls one counter, without a loop of variable length. The
  price is **false waiting**: `C0` waits for `P2`, although it reads only `P0` and `P1`.
- **Several Events per wait (MPK).** `C0` starts once `P0` and `P1` are done. The price is that each wait
  polls several counters, and that there are more counters.

We chose the first because the tile sizes in use divide each other. If that changes, `mkt.event_wait` could
take the range of Events from `floor(c * T_c / T_p)` to `floor((min((c + 1) * T_c, E) - 1) / T_p)`, each with
trigger count 1. That gives the exact dependencies and still works for a symbolic `B`.

### Planned: merging Events across edges

If $P$ feeds two consumers and both edges have the same spans and trigger counts, one `mkt.events` could
serve both, and $P$ would signal once instead of twice. It is enough to look up the edges by producer, result,
spans and trigger counts. In the same way, two producers that one consumer waits for at the same points
could share an Event with the sum of their counts.

---

## 5. The Result and Its Lowering

```text
EventPlan
└── edges: Vec<EdgeEvents>                    // one per gated edge
      ├── edge: GatedEdge                     // producer and result, consumer and operand
      ├── wait_granularity: Task | StreamStep
      └── dims: Vec<DimEvents>                // one per tensor dimension
            ├── extent:  Dim                  // Static(N) or Symbolic(B)
            ├── span:    EventSpan            // WholeDim | Tiled(G)
            └── trigger: DimTriggerCount      // Uniform(k) | WithTail { interior, tail }
```

`verify_scheduled_graph` returns this plan and `lower_mks_to_mkt` lowers it as it is (Criterion 1). Each
`EdgeEvents` becomes one `mkt.events`. The coordinate of a signal or wait along a dimension is `c / (G / T)`,
or `0` for `WholeDim`.

### Example 1: two-layer MLP, `r: [B, 4096]`, `wait = stream_step`

![Combining 1D Event Spans into a 2D Event Grid](../../../../docs/assets/Event2DProduct.png)

- The producer `MatMul1 + ReLU` has `grid = [d0: 128, d1: 128]`, so it writes `[Tiled(128), Tiled(128)]`.
- The consumer `MatMul2` has `grid = [d0: 128, d1: 128], stream = [d2: 64]`, so it reads
  `[Tiled(128), Tiled(64)]`.
- Both dimensions are case 2: `Tiled(128)` with `Uniform(1)`.
- **Result:** `mkt.events <[cdiv(B, 128), 32]>` with trigger count 1. The producer signals `ev_r[ti, tj]`, and
  step `k` of the consumer waits for `ev_r[ti, k // 2]`.

### Example 2: the same with `wait = task`

- The consumer now reads `[Tiled(128), Untiled]`.
- Dimension 1 is case 3a: `WholeDim` with `Uniform(32)`.
- **Result:** `mkt.events <[cdiv(B, 128), 1]>` with trigger count 32. The producer signals `ev_r[ti, 0]`, and the
  consumer waits for it once before its loop. This is what pair enumeration and both fusions give in §2.
