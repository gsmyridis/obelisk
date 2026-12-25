# Dependency Analysis & Cross-SM Event Planning (`mks`)

This document specifies how Obelisk derives cross-SM synchronization (**Events**) between
scheduled `mkf.kernel` operations—following the SM-level task-graph (`tGraph`) model of **MPK**
(_"MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs"_, arXiv:2512.22219), upgraded
to **parametric, closed-form construction** so every Event family and trigger count is statically
verified for arbitrary symbolic sizes `B >= 1` (Criterion 5).

Shared terms are defined in [`CONTEXT.md`](../../../../CONTEXT.md). The full `mks` specification
lives in [`Design.md`](Design.md) (§5), wait-granularity tradeoffs live in
[`TileSelection.md`](TileSelection.md) (§4), intra-Task phase derivation lives in
[`PhaseDerivation.md`](PhaseDerivation.md), and the implementation lives in
[`src/analysis/events.rs`](../src/analysis/events.rs).

---

## 1. Task Footprints & Dependency Analysis

In a barrier-free megakernel, a producer kernel $P$ and consumer kernel $C$ sharing an intermediate
tensor $T$ of shape $[E_0, \dots, E_{r-1}]$ (a **gated edge**) execute concurrently across SMs.
(Graph entry arguments already resident in HBM—**ungated operands** such as `x`, `w1`, `w2`—carry
no producer-consumer dependency and generate no Events.)

### Task footprints (`OutBox` and `InBox`)

Each producer Task $t_1$ is indexed by its `grid` coordinates, and each consumer synchronization
point $t_2$ is indexed by its `grid` coordinates—plus its `stream` step coordinate when
`wait = stream_step`. Because every `mkf.kernel` access map is a **projected permutation** (each
tensor dimension binds to at most one distinct axis or pinned `0`, with no diagonals or affine
skews), every producer write region $\text{OutBox}(t_1)$ and consumer read region
$\text{InBox}(t_2)$ is an **exact axis-aligned box**—a Cartesian product of $r$ independent 1D
intervals:

$$\text{OutBox}(t_1) = \prod_{d=0}^{r-1} I^{(P)}_d(t_1), \qquad \text{InBox}(t_2) = \prod_{d=0}^{r-1} I^{(C)}_d(t_2)$$

For each dimension $d$ with extent $E_d$, [`producer_dim_access`](../src/analysis/events.rs) and
[`consumer_dim_access`](../src/analysis/events.rs) classify the 1D interval (`DimAccess`):

| Role | Access map entry | Axis placement | `wait` granularity | `DimAccess` | 1D interval $I_d$ |
| --- | --- | --- | --- | --- | --- |
| **Producer** | `PinnedZero` or `stream` axis | — | — | `Untiled` | $[0, E_d)$ (one Task writes whole dim before signaling) |
| **Producer** | `grid` axis with tile $T_p$ | `grid` | — | `Tiled(T_p)` | $[p \cdot T_p,\; \min((p+1) T_p, E_d))$ |
| **Consumer** | `PinnedZero` | — | any | `Untiled` | $[0, 1)$ |
| **Consumer** | `grid` axis with tile $T_c$ | `grid` | any | `Tiled(T_c)` | $[c \cdot T_c,\; \min((c+1) T_c, E_d))$ |
| **Consumer** | `stream` axis with tile $T_c$ | `stream` | `task` | `Untiled` | $[0, E_d)$ (waits once before loop for whole dim) |
| **Consumer** | `stream` axis with tile $T_c$ | `stream` | `stream_step` | `Tiled(T_c)` | $[k \cdot T_c,\; \min((k+1) T_c, E_d))$ (waits per step `k`) |

### Overlap condition

A consumer point $t_2$ depends on a producer Task $t_1$ if and only if their footprints intersect:

$$\text{OutBox}(t_1) \cap \text{InBox}(t_2) \neq \emptyset \iff \forall d \in \{0,\dots,r-1\},\; I^{(P)}_d(t_1) \cap I^{(C)}_d(t_2) \neq \emptyset$$

To enforce every such dependency without a whole-GPU barrier, Obelisk introduces **Event** nodes
$e$ (atomic `u32` counters in HBM/L2). Following MPK's notation, define for any Event $e$:

- **$\text{InTasks}(e)$:** the set of producer Tasks that atomically signal $e$ upon completing
  their writes (`mkt.event_signal`).
- **$\text{OutTasks}(e)$:** the set of consumer Tasks (or stream steps) that wait on $e$ before
  reading (`mkt.event_wait`).
- **$\text{Trigger}(e) = |\text{InTasks}(e)|$:** the exact completion count $e$ must reach before
  any member of $\text{OutTasks}(e)$ may proceed.

---

## 2. Event Fusion & Obelisk's Closed-Form Construction

### How MPK builds and fuses Events (explicit pair enumeration)

For two operators sharing a tensor, **MPK** (arXiv:2512.22219) enumerates every concrete task pair
$(t_1, t_2)$ whose regions overlap and creates a pairwise Event $e$ with edges $(t_1, e)$ and
$(e, t_2)$. Because pairwise enumeration explodes to $O(|T_1| \times |T_2|)$ events, MPK then runs
two complementary **event fusion** passes to collapse redundant synchronization points:

- **Predecessor-set fusion:** merge events $e_1, e_2$ with $\text{InTasks}(e_1) = \text{InTasks}(e_2)$
  (triggered simultaneously by the exact same producers; merged event has
  $\text{OutTasks}(e) = \text{OutTasks}(e_1) \cup \text{OutTasks}(e_2)$).
- **Successor-set fusion:** merge events $e_1, e_2$ with $\text{OutTasks}(e_1) = \text{OutTasks}(e_2)$
  (awaited by the exact same consumers, so keeping them separate yields no extra parallelism; merged
  event has $\text{InTasks}(e) = \text{InTasks}(e_1) \cup \text{InTasks}(e_2)$ and
  $\text{Trigger}(e) = |\text{InTasks}(e_1)| + |\text{InTasks}(e_2)|$).

For example, on one row `ti` of `MatMul1 → MatMul2` (`32` producer column tiles `P0..P31`, `32`
consumer column tiles `C0..C31`, `wait = task`):

```text
MPK Step 1 — Pairwise enumeration:        32 × 32 = 1,024 events per row
  P_p ──► e_{p,c} ──► C_c   (for all p, c in 0..31)

MPK Step 2 — Predecessor-set fusion:      1,024 ──► 32 events per row
  (same InTasks = {P_p})
  P_p ──► e_p ──► {C_0, ..., C_31}

MPK Step 3 — Successor-set fusion:        32 ──► 1 event per row
  (same OutTasks = {C_0, ..., C_31})
  {P_0, ..., P_31} ──► e_{ti} (trigger = 32) ──► {C_0, ..., C_31}
```

### How Obelisk derives the fused Event family directly (`O(rank)`, symbolic `B`)

MPK's explicit pair enumeration requires concrete tensor shapes at compile time (it cannot
enumerate `cdiv(B, 128)` pairs for symbolic `B`). Obelisk instead enforces a **V1 Single-Event-Per-Edge
Constraint**:

> **V1 Single-Event-Per-Edge Constraint:** For each gated edge ($P \to C$), every producer Task
> signals **exactly one** Event coordinate and every consumer synchronization point polls
> **exactly one** Event coordinate, with a **compile-time constant trigger count** valid for every
> value of every symbolic dimension $\ge 1$. *(Equivalently, along each tensor dimension, no
> producer tile and no consumer wait span crosses an Event boundary.)*

Because Obelisk's footprints are exact Cartesian products of 1D intervals, solving this constraint
per dimension gives a closed-form $O(\text{rank})$ construction via
[`align_dim`](../src/analysis/events.rs):

1. Along each dimension $d$, `align_dim` computes the finest repeating synchronization boundary
   (**`EventSpan`** $G_d$: either `WholeDim` or `Tiled(G)`) where every producer tile signals
   exactly one Event coordinate $q_d$ and every consumer slice waits on one Event coordinate $q_d$.
2. The fused **parametric Event family** is the Cartesian product of those 1D event grids, indexed
   by $\vec{q} = (q_0, \dots, q_{r-1})$:
   $$\text{InTasks}(e_{\vec{q}}) = \prod_{d=0}^{r-1} \text{InTasks}_d(q_d), \qquad \text{Trigger}(e_{\vec{q}}) = |\text{InTasks}(e_{\vec{q}})| = \prod_{d=0}^{r-1} \tau_d(q_d)$$
3. **Sub-task (`wait = stream_step`) extension:** whereas whole-task MPK treats every consumer Task
   $t_2$ as waiting before launch (`wait = task`, collapsing dim 1 to `trigger = 32`), setting
   `wait = stream_step` models each consumer K-loop step $k$ as its own synchronization point
   $t_2 = (ti, tj, k)$, yielding 32 per-tile Events `e[ti, 0..31]` with `trigger = 1`—exposing
   L2-hot wavefront overlap and eliminating 32-way atomic contention.

---

## 3. Per-Dimension Alignment Rules (`align_dim`)

For a single dimension $d$ with extent $E_d$, producer access, and consumer access,
[`align_dim`](../src/analysis/events.rs) selects the exact fused `(EventSpan, DimTriggerCount)`:

| Case | Producer | Consumer | Extent $E_d$ | `EventSpan` | `DimTriggerCount` ($\tau_d$) | Induced fusion structure |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | `Untiled` | Any | Any | `WholeDim` | `Uniform(1)` | Single producer covers whole dim; predecessor-fused across all consumers |
| **2** | `Tiled(T_p)` | `Tiled(T_c)`, $T_p \bmod T_c == 0$ | Static or symbolic | `Tiled(T_p)` | `Uniform(1)` | 1 producer per Event (`InTasks` size 1); predecessor-fused across $m = T_p/T_c$ consumer tiles |
| **3a** | `Tiled(T_p)` | `Untiled` | Static $N$ | `WholeDim` | `Uniform(ceil(N / T_p))` | All $\lceil N / T_p \rceil$ producers successor-fused into 1 Event |
| **3b** | `Tiled(T_p)` | `Tiled(T_c)`, $T_p \bmod T_c \neq 0$ | Static $N$ | `Tiled(G)`, $G = \text{lcm}(T_p, T_c)$ (or `WholeDim` if $G \ge N$) | `Uniform(G / T_p)` or `WithTail { interior, tail }` | $G/T_p$ producers fused per interior span; exact tail count on partial final span |
| **4 & 5** | `Tiled(T_p)` | `Untiled`, or $T_p \bmod T_c \neq 0$ | **Symbolic `B`** | **Rejected** (`SymbolicFanIn` / `MisalignedSymbolicDim`) | Cannot be a compile-time constant | $|\text{InTasks}(e)|$ would depend on runtime `B` |

![1D Cross-SM Event Alignment Rules](../../../../docs/assets/EventAlignmentCases.png)

### Case 2: Exact multiple $T_p = m \cdot T_c$ ($m \ge 1$) — Constant `Uniform(1)` on Symbolic `B`

```text
Producer (T_p = 128): |────── P0 (0..128) ──────|────── P1 (128..256) ──────|── P2 (tail) ──|
Consumer (T_c = 64):  |── C0 ──|── C1 ──|── C2 ──|── C3 ──|── C4 ──|
Events   (G = 128):   |──── E0 (trig = 1) ──────|──── E1 (trig = 1) ────────|── E2 (trig=1)─|
  InTasks(E_q)  = { P_q }             (|InTasks| = 1, even on unaligned symbolic tail!)
  OutTasks(E_q) = { C_{2q}, C_{2q+1} }  (predecessor-fused into one Event!)
```

Every consumer slice lies strictly inside a single producer tile (`c` waits on `E[c // m]`), so
`Uniform(1)` holds identically for every static or symbolic extent $E_d \ge 1$.

### Case 3b: Static `lcm` & Partial-Tail Deadlock Prevention (`WithTail`)

When $T_p \bmod T_c \neq 0$ on static extent $N$, a consumer tile can straddle multiple producer
tiles. Grouping at $G = \text{lcm}(T_p, T_c)$ fuses every coupled producer/consumer block into one
Event:

- If $G \ge N$ (e.g., $T_p = 128, T_c = 192, N = 200 \Rightarrow G = 384 \ge 200$), the dimension
  collapses to `WholeDim` with `Uniform(ceil(N / T_p))` = `Uniform(2)`.
- If $G < N$ and $N \bmod G \neq 0$, the final partial span covers **fewer** producer tiles than
  interior spans. For $T_p = 64$, $T_c = 128$, $N = 320$ ($G = 128$):

```text
Producer (T_p = 64): |  P0  |  P1  |  P2  |  P3  |  P4  |   (5 producer tiles)
                     0     64    128    192    256    320
Events   (G = 128):  |───── E0 ────|───── E1 ────|─ E2 ─|
InTasks(E_q):          {P0, P1}       {P2, P3}     {P4}
Trigger |InTasks|:        2              2           1      ◄── tail only has 1 producer!
```

$$\text{interior} = \frac{G}{T_p} = 2, \qquad \text{tail} = \left\lceil \frac{N}{T_p} \right\rceil - \left\lfloor \frac{N}{G} \right\rfloor \cdot \frac{G}{T_p} = 5 - 2 \cdot 2 = 1$$

Using `Uniform(2)` on `E2` would wait forever for a nonexistent 6th producer tile (**deadlock**).
`DimTriggerCount::WithTail { interior: 2, tail: 1 }` preserves exact progress on every coordinate.

### Cases 4 & 5: Why Symbolic Fan-In and Misalignment Are Rejected (Criterion 5)

- **`MisalignedSymbolicDim`:** with $T_p = 64, T_c = 128$ over symbolic `B`, the tail span needs
  `1` producer when `B = 320` and `2` when `B = 384`. Because $|\text{InTasks}(e_{\text{tail}})|$
  depends on `B % 128`, it violates compile-time constant trigger counts.
- **`SymbolicFanIn`:** with $T_p = 128$ and `Untiled` consumer over symbolic `B`,
  $|\text{InTasks}(e)| = \lceil B / 128 \rceil$ depends on `B`, so it is rejected.

---

## 4. Cross-Edge Event Fusion: Comparison with MPK

| Property | MPK (`arXiv:2512.22219`) | Obelisk (`events.rs`) |
| --- | --- | --- |
| **Within one `(P -> C)` edge** | Enumerates $O(\|T_1\| \times \|T_2\|)$ concrete pairs, then runs predecessor-set + successor-set fusion | Computes the already-fused Event family directly in $O(\text{rank})$ closed form |
| **Symbolic batch size `B`** | Not supported (requires concrete task list) | Parametric `cdiv(B, T)` Events with static trigger proofs for all $B \ge 1$ |
| **Sub-task overlap** | Whole-task wait (`wait = task`) | Both `wait = task` and `wait = stream_step` |
| **Across *different* edges (multi-use fan-out / fan-in)** | Global predecessor-set & successor-set fusion merges events across multiple consumer or producer ops | **Per-edge today** (`analyze_producer_consumer_edge` emits one `EdgeEventSpec` per gated operand) |

![MPK vs. Obelisk — Power-of-2 Aligned Tiles](../../../../docs/assets/MPKvsObelisk_Aligned.png)

![MPK vs. Obelisk — Non-Power-of-2 Straddling Tiles](../../../../docs/assets/MPKvsObelisk_NonPow2.png)

### Tradeoff on Straddling Tiles: False Waiting vs. Multi-Event Polling

When producer and consumer tile sizes divide one another ($T_p \mid T_c$ or $T_c \mid T_p$, which
covers all power-of-2 GPU tile pairs), MPK and Obelisk produce the **exact same per-edge Event
graph**: every consumer polls 1 Event with **zero false waiting**.

When tiles straddle ($\neg(T_p \mid T_c) \land \neg(T_c \mid T_p)$, such as `64` vs. `96`), there is
an inherent tension between **false waiting** and **polling multiple Events**:

- **Obelisk V1 (`lcm` single-Event constraint):** collapses each $\operatorname{lcm}(T_p, T_c)$
  block into 1 Event (`E0`, `trigger = 3`). Every consumer executes **1** `ld.acquire.gpu` poll with
  no variable-length wait loop (Criterion 6) and fewer L2 counters, **at the cost of false waiting**
  (`C0` conservatively waits for `P2` even though it only reads `P0, P1`).
- **MPK (or per-producer range-wait):** keeps separate Events (`e0, e1, e2`), eliminating false
  waiting (`C0` starts as soon as `P0, P1` finish), **at the cost of polling multiple counters** per
  consumer and storing more L2 counters.

Because real Tensor Core / TMA schedules use power-of-2 / dividing tiles, V1 chooses the single-Event
constraint; if a future workload requires non-dividing tiles, `mkt.event_wait` can be extended to a
closed-form range `[floor(c*Tc / Tp) ..= floor((min((c+1)*Tc, E) - 1) / Tp)]` over `trigger = 1`
producer Events—matching MPK's exact dependencies while preserving $O(\text{rank})$ compile time and
symbolic `B`.

### Planned Cross-Edge Event Fusion Opportunity

When a multi-use producer $P$ feeds two consumers $C_1$ and $C_2$ with identical `(span, trigger)`
(e.g., `RMSNorm` feeding separate `Q_proj` and `K_proj` kernels), both edges have identical
$\text{InTasks}(e)$. Deduplicating `EdgeEventSpec`s keyed by
`(producer, producer_result_idx, spans, triggers)` into a single `mkt.events` gives MPK's
global **predecessor-set fusion** in $O(\text{edges})$ time—so $P$ executes one `event_signal`
instead of two—without ever enumerating concrete task pairs. Likewise, two independent producers
feeding one consumer with identical $\text{OutTasks}(e)$ can merge via **successor-set fusion** by
summing their trigger counts.

---

## 5. Data Structures, `mkt` / `mkgen` Handoff, & Walkthroughs

```text
EventPlan
└── edges: Vec<EdgeEventSpec>                 // one per gated (producer -> consumer) operand
      ├── producer, producer_result_idx
      ├── consumer, consumer_operand_idx
      ├── wait_granularity: Task | StreamStep
      └── dims: Vec<DimEventSpec>             // one per tensor dimension 0..rank
            ├── extent:          Dim          // Static(N) or Symbolic(B)
            ├── producer_access: DimAccess    // Untiled | Tiled { axis, tile_size }
            ├── consumer_access: DimAccess
            ├── span:            EventSpan    // WholeDim | Tiled(G)
            └── trigger:         DimTriggerCount  // Uniform(k) | WithTail { interior, tail }
```

**Zero raising (Criterion 1):** `LowerMksToMkt` lowers each `EdgeEventSpec` directly into an
`mkt.events` (`mkt.bounds`, `mkt.triggers`) plus structured `mkt.event_signal` /
`mkt.event_wait` coordinate maps (`c_i / (G / T)` or `0` for `WholeDim`), and `mkgen` lowers those
directly to GPU-scope `atom.add.release.gpu.u32` / `ld.acquire.gpu.u32` (and
`dim_trigger_with_tail` for `WithTail` dims).

### Walkthrough 1: Two-Layer MLP (`r: [B, 4096]`) with `wait = { in 0: stream_step }`

![Combining 1D Event Spans into a 2D Event Family](../../../../docs/assets/Event2DProduct.png)

- Producer `MatMul1 + ReLU`: `grid = [d0: 128, d1: 128]` → `[Tiled(128), Tiled(128)]`.
- Consumer `MatMul2`: `grid = [d0: 128, d1: 128], stream = [d2: 64]` → `[Tiled(128), Tiled(64)]`.
- Dim 0 (`B`): Case 2 (`128 % 128 == 0`) → `Tiled(128)`, `Uniform(1)`.
- Dim 1 (`4096`): Case 2 (`128 % 64 == 0`) → `Tiled(128)`, `Uniform(1)`.
- **Result:** `mkt.events <[cdiv(B, 128), 32]>`, total trigger `1 × 1 = 1`; producer signals
  `ev_r[ti, tj]`, consumer step `k` waits on `ev_r[ti, k // 2]`.

### Walkthrough 2: Two-Layer MLP (`r: [B, 4096]`) with `wait = task`
- Same schedules with `wait = task` → Consumer access on `r` is `[Tiled(128), Untiled]`.
- Dim 0 (`B`): Case 2 → `Tiled(128)`, `Uniform(1)`.
- Dim 1 (`4096`): Case 3a → `WholeDim`, `Uniform(ceil(4096 / 128) = 32)`.
- **Result:** `mkt.events <[cdiv(B, 128), 1]>`, total trigger `1 × 32 = 32`; producer signals
  `ev_r[ti, 0]`, consumer waits once before its K-loop for `ev_r[ti, 0] >= 32`—identical to the
  result of MPK's pairwise enumeration + predecessor-set + successor-set fusion.

### Walkthrough 3: Padded Static `lcm` (`WithTail`) & Rejected Symbolic Cases
- **Static padded (`[B, 320]`, `T_p = 64`, `T_c = 128`, `wait = stream_step`):** Dim 1 yields
  `Tiled(128)` with `WithTail { interior: 2, tail: 1 }` (`E0` and `E1` wait for 2 producers; tail
  `E2` waits for 1).
- **Rejected symbolic:** `Tiled(64)` vs. `Tiled(128)` on symbolic `B` → `Err(MisalignedSymbolicDim)`;
  `Tiled(128)` vs. `Untiled` on symbolic `B` → `Err(SymbolicFanIn)`.
