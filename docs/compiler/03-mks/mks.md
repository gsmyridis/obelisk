# Dialect `mks`

`mks` is the dialect that is responsible for expressing
target-agnostic schedule of tasks on the different SMs.
`TargetSpec` or an autotuner supplies numeric tile sizes, while the IR and all analyses remain **target-neutral** shared across every GPU architecture.
How the tiles have been chosen is not important in this context.

## Declarative Schedule & Axis Partition

```text
mks.schedule <
  grid    = [d0: 128, d1: 128],
  cluster = [d0: 2, d1: 1],          // optional; default = 1 per grid axis (single SM)
  stream  = [d2: 64],
  wait    = { in 0: stream_step },   // optional; default = task
  reuse   = { in 0: reload }         // optional for multi-pass: reload | retain
>
```

`mks.schedule` references kernel inputs by **operand index** (`in 0`),
never SSA value names.

An `mks.schedule` lists the following information.

### `grid`

The `grid` describes how the kernel is distributed in space (tiled) across tasks, possibly on different SMs.
It contains the axes and the size of the tiles.
In the example above, each task computes on `128x128` output tile `(ti, tj)`.

### `cluster`

`cluster` (optional, default `1` along every `grid` axis) specifies how many cooperating CTAs/SMs split one logical `grid` tile (for example, Blackwell `tcgen05` 2-CTA cooperative MMA or Hopper TMA multicast).
Every axis in `cluster` must belong to `grid`, have a positive CTA count, and evenly divide that axis's `grid` tile size (`grid_tile % cluster_size == 0`) so each CTA gets an equal static sub-tile while Event footprints still treat the full `grid` tile as one logical Task.

### `stream`

The `stream` describes computations iterated through time inside a task.
It contains the axes walked sequentially inside a single task, ordered outer-to-inner.
In the example, each task sweeps `d2` (`K = 4096`) in `64`-element **stream steps**.

### `wait`

A gated operand is a kernel input that is produced (written) by an earlier mkf.kernel in the same graph, so the consuming kernel cannot safely read it until an Event signals that the producer’s writes have completed.
Its opposite is an ungated operand: a graph input already sitting in HBM before the megakernel starts, which any Task can read immediately with no Event wait.

`wait` (optional, default `task`): for a gated operand (`in 0`), whether the consumer Task waits once before its stream starts (`task`), or waits per stream-step (`stream_step`) so it can read tiles of `%r` while they are still hot in L2.

### `reuse`

`reuse` (optional): for multi-pass kernels (like uncommuted `RMSNorm → MatMul`, which sweeps `d2` twice), whether an input used in multiple passes is reloaded from HBM or retained in `SMEM`.

## Footprints

Before `mks.schedule` is attached, an unscheduled `mkf.kernel` spans the whole iteration space (and whole tensors).
Once scheduled, each `grid` tile becomes a Task, and because every `mkf.kernel` access map binds each tensor dimension to at most one distinct axis (or `pinned 0`), every Task's footprint is an **exact axis-aligned box** -- one independent `[lo, hi)` interval per tensor dimension:

- `grid` axis `a` with tile size $T_a$: $[g_a \cdot T_a, \min((g_a + 1) \cdot T_a, E_a))$.
- `stream` axis `a` with tile size $T_a$: $[0, E_a)$ for `wait = task`, or $[s \cdot T_a, \min((s + 1) \cdot T_a, E_a))$ when `wait = stream_step`.
- Pinned `0`: $[0, 1)$.

Because box overlap decomposes into independent 1D interval checks per dimension, for a gated operand written by a producer task `P` (tile $T_p$) and read by a consumer task `C`

Each producer Task $T_1$ is indexed by its `grid` coordinates, and each consumer synchronization point $T_2$ is indexed by its `grid` coordinates -- plus its `stream` step coordinates when `wait = stream_step`.
Because every `mkf.kernel` access map is a projected permutation every producer write region $\text{WriteBox}(T_1)$ and consumer read region $\text{ReadBox}(T_2)$ is an exact axis-aligned box -- a Cartesian product of $r$ independent 1D intervals:

$$\text{WriteBox}(t_1) = \prod_{d=0}^{r-1} I^{(P)}_d(t_1), \qquad \text{ReadBox}(t_2) = \prod_{d=0}^{r-1} I^{(C)}_d(t_2)$$

with $I_d^{(P)}(t_1)$ being the 1D interval `[lo, hi)` of indices along dimension $d$ of tensor $T$ that producer Task $t_1$ writes to.

### Overlap Condition

A consumer (synchronisation) point $t_2$ depends on a producer Task $t_1$ if and only if their footprints intersect:

$$\text{WriteBox}(t_1) \cap \text{ReadBox}(t_2) \neq \emptyset \iff \forall d \in {0,\dots,r-1},; I^{(P)}_d(t_1) \cap I^{(C)}_d(t_2) \neq \emptyset$$

To enforce every such dependency without a whole-GPU barrier, Obelisk introduces `Event` nodes $e$ (atomic `u32` counters in HBM/L2).

## Event Fusion & Obelisk's Closed-Form Construction

### How MPK builds and fuses Events (explicit pair enumeration)

For two operators sharing a tensor, MPK enumerates every concrete task pair $(t_1, t_2)$ whose regions overlap and create a pairwise Event $e$ with edges $(t_1, e)$ and $(e, t_2)$.
Because pairwise enumeration explodes to $O(|T_1| \times |T_2|)$ events, MPK then runs two complementary event fusion passes to collapse redundant synchronization points.

It is not just to shrink the compiler graph; every unfused Event and edge costs real L2 traffic and latency on the GPU.

Taking an example of matmul with 32 producer tiles `P0`...`P31` and 32 consumer tiles `C0`...`C31` under `wait = task`, without event fusion we have `32 x 32 = 1024` events per tile-row.
The cost is:

- Producer cost: Every producer `P_p` must execute 32 separate `release` atomic signals (32 L2 round trips!) instead of 1.
- Consumer cost: Every consumer `C_c` must poll 32 separate counters before it can start.
- Memory & reset cost: 1024 x more counters per tile-row occupying L2 and needing reset between launches.
- Runtime Limit: MPK's scheduler also limits how many Events a single Task can wait on or signal, so raw pairwise fan-in / fan-out won't even fit in a Task descriptor.

To reduce the costs, MPK runs two complementary event fusion passes to collapse redundant synchronization points:

- Predecessor-set fusion:
  `P_p -> {e_{p, 0}, ..., e_{p,31}}` collapses to `P_p -> e_p -> {C_0, ..., C_31}`. It is free because all 32 pairwise events were triggered at the exact same instant by `P_p`.
  This collapse cuts producer signals from 32 to 1 per producer Task (1024 to 32) per row.
- Successor-set fusion:
  `{e_0, ..., e_31} -> C_c` collapses to `{P_0, ..., P_31} -> e -> {C_0, ..., C_31}`. After the first pass, each of the 32 consumers of a row waits for the same 32 Events, one per producer. No consumer can start before all of them have fired, so one Event that counts 32 signals says the same.
  This collapse cuts the polls from 32 to 1 per consumer Task, and the Events from 32 to 1 per row.
  It only applies because every consumer waits for the whole row at once. If a consumer waited before each stream step for the tile of that step, the steps would wait for different Events, and there would be nothing to merge.

### How Obelisk derives the fused Event family directly

MPK's explicit pair enumeration requires concrete tensor shapes at compile time (it cannot enumerate `ceil_div(B, 128)` pairs for symbolic `B`).
Instead, Obelisk enforces a **Single-Event-Per-Edge Constraint** (V1):

> For each gated edge ($P \to C$), every producer Task signals **exactly one** Event coordinate and every consumer synchronization point polls **exactly one** Event coordinate, with a **compile-time constant trigger count** valid for every value of every symbolic dimension $\ge 1$.

Because Obelisk's footprints are exact Cartesian products of 1D intervals, we can solve this constraint independently along each dimension in $O(\text{rank})$ time without enumerating concrete task pairs.

1. Along each dimension $d$, we compute the finest repeating synchronization boundary (`EventSpan` $G_d$: either `WholeDim` or `Tiled(G)`) where every producer tile signals exactly one Event coordinate $q_d$ and every consumer slice waits on one Event coordinate $q_d$.

Along one dimension $d$, we want to draw vertical Event walls (splitting the axis into Event spans `E0, E1, ...` of width $G_d$) so that:

- Every producer tile sits completely inside one Event span -> signals exactly 1 Event coordinate $q_d$.
- Every consumer wait span sits completely inside one Event span -> waits on exactly 1 Event coordinate $q_d$.

```text
Position:  0        64   96   128       192       256  288  320       384
           |         |    |    |         ║         |    |    |         ║
Producer:  |─── P0 ──|─── P1 ──|─── P2 ──║─── P3 ──|─── P4 ──|─── P5 ──║
Consumer:  |───── C0 ─────|───── C1 ─────║───── C2 ─────|───── C3 ─────║
           |                             ║                             ║
Events:    |═════════════ E0 ════════════║═════════════ E1 ════════════║
                         G = 192                        G = 192
                     (trig = 3: P0,P1,P2)           (trig = 3: P3,P4,P5)
```

Notice the tradeoff visible right in the `64` vs. `96` diagram above.
When producer and consumer tile sizes divide one another ($T_p \mid T_c$ or $T_c \mid T_p$, which covers all power-of-2 GPU tile pairs), MPK and Obelisk produce the **exact same per-edge Event graph**: every consumer polls 1 Event with zero false waiting.

![MPK vs. Obelisk — Power-of-2 Aligned Tiles](../../assets/MPKvsObelisk_Aligned.png)

When tile sizes **straddle** (neither divides the other, as in `64` vs. `96`), there is an inherent tension between **false waiting** and **polling multiple Events**:

- **Obelisk V1 (single Event per `lcm` block):** collapses `{P0, P1, P2}` into one Event `E0` (`trigger = 3`). Every consumer executes a single poll with no variable-length wait loop and fewer L2 counters, **at the cost of false waiting** (`C0` only reads `P0` and `P1`, yet still waits for `P2` to finish).
- **MPK (multiple Events):** keeps three separate Events (`e0, e1, e2`), so `C0` starts as soon as `P0` and `P1` finish with **no false waiting**, **at the cost of polling multiple counters** per consumer (`e0` and `e1`) and keeping more counters in L2.

![MPK vs. Obelisk — Non-Power-of-2 Straddling Tiles](../../assets/MPKvsObelisk_NonPow2.png)

Because real Tensor Core and TMA schedules almost always use power-of-2 / dividing tile sizes (`32, 64, 128, 256`), Obelisk V1 keeps the single-Event constraint. If a future workload genuinely needs straddling tiles, the same closed-form approach can switch to `trigger = 1` per-producer Events with a consumer range-wait over $\left[\lfloor c T_c / T_p \rfloor,\; \lfloor (\min((c+1) T_c, E) - 1) / T_p \rfloor\right]$ — removing false waiting without falling back to MPK's pairwise enumeration or losing symbolic `B`.

Whenever the producer tile size $T_p$ and the wait span of the consumer $T_c$ do not divide one another, MPK's algorithm produces a tGraph in which consumers poll multiple Events.
Obelisk's consumers always poll a single Event per edge, at the cost of **false waiting** (false dependencies).

#### Benefits of Obelisk's Closed-Form Event Construction over MPK

For all dividing / power-of-2 GPU tile pairs, Obelisk produces the exact same per-edge Event graph as MPK. Below is **why** Obelisk's closed-form construction wins in five places and **how** each works on a two-layer MLP (`MatMul1 + ReLU → MatMul2`, intermediate `r: [B, 4096]`, tiles `128 × 128 × 64`).

##### 1. Symbolic dimensions (`B`) — compile once, run any batch size

- **Why MPK cannot do this:** MPK's algorithm literally iterates over concrete producer and consumer tiles to build its event list:
  ```text
  for ti in 0 .. ceil(B / 128):   // requires concrete B at compile time!
    for tj in 0 .. 32: ...
  ```
  If `B` changes at runtime (as in every LLM decode/prefill batch), MPK must either **recompile** for the new `B` or **pad** up to a fixed bucket (e.g. padding `B = 17` to `32` wastes 47% of the work).
- **How Obelisk does it:** `align_dim` only checks tile divisibility — `128 % 128 == 0` on dim 0 (`B`) and `128 % 64 == 0` on dim 1 (`4096`) — which holds for **every** $B \ge 1$ (including partial tails like `B = 300`). `mkt` emits a parametric Event family:
  ```mlir
  ev_r = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 32]>
  ```
  At launch time, the host reads concrete `B`, allocates `ceildiv(B, 128) * 32` counters, and sets `B` in the TMA descriptor — TMA hardware automatically zero-fills out-of-bounds rows on the final tail tile with zero branches in the GPU kernel.

##### 2. $O(\text{rank})$ compile time instead of $O(|T_1| \times |T_2|)$

- **Why MPK slows down at scale:** Take a single MLP edge at prefill `B = 8192`, `K = N = 4096` (`64` tile-rows × `32` col tiles = `2,048` producers and `2,048` consumers).
  - MPK Step 1 enumerates `64 × (32 × 32) = 65,536` pairwise event objects for that **one** edge, then runs two set-equality fusion passes over them. Across a 32-layer LLM (~10 edges/layer), that is millions of pairwise edges — expensive to rebuild for every candidate schedule during autotuning.
- **How Obelisk does it:** `align_edge` loops over `0 .. rank(r)` — literally **2 calls** to `align_dim` (~10 integer operations total), completely independent of `B`, `K`, and `N`. Testing dozens of candidate schedules in an autotuner takes microseconds.

##### 3. Zero HBM Event-table fetches on the GPU

- **Why MPK needs descriptor tables:** Because MPK's fused graph is a general concrete graph of tasks and events, each SM must fetch a task descriptor from HBM to learn which event IDs and trigger counts to use:
  ```text
  // MPK (table-driven on the GPU)
  desc  = load_hbm(task_table[task_id])     // HBM/L2 fetch per Task
  ev_id = desc.wait_event_id                // extra registers + memory traffic
  wait(events[ev_id], desc.trigger_count)
  ```
- **How Obelisk avoids it:** Because `EventSpan`, divisors (`128 / 64 = 2`), and trigger counts (`1`) are compile-time constants, `mkgen` compiles the coordinate map directly into register arithmetic with zero descriptor tables:
  ```mojo
  // Obelisk (closed-form arithmetic in registers)
  var ev_idx = ti * 32 + (k >> 1)           // 2 integer ALU ops, zero HBM reads
  event_wait(ev_r, ev_idx, UInt32(1))       // trigger = 1 is a compile-time immediate
  ```

##### 4. Native sub-task `wait = stream_step` pipelining (L2-hot overlap)

- **Why whole-task waiting loses performance:** Under `wait = task` (`trigger = 32`), all 32 producers in row `ti` issue `atomicAdd` to the **same** counter `ev[ti, 0]` (32-way contention), and every consumer in row `ti` stays idle until the entire `4096`-wide row finishes (risking eviction of early tiles from L2 to HBM):
  ```text
  wait = task (trigger = 32):
    MatMul1 row ti: [ P0 | P1 | P2 | ... | P31 ] ─(32× atomicAdd on ev[ti,0])─►
    MatMul2 row ti: [ ░░░░░░░ 100% IDLE ░░░░░░░ ] [ k=0 | k=1 | k=2 | ... ]  (early tiles may miss L2)

  wait = stream_step (trigger = 1):
    MatMul1 row ti: [ P0 ] [ P1 ] [ P2 ] ...        (each P_j writes its OWN ev[ti, j], zero contention!)
    MatMul2 row ti:        [ k=0,1 ] [ k=2,3 ] ...  (reads P0 while still hot in L2!)
  ```
- **How Obelisk does it:** Switching `wait` from `task` to `stream_step` simply changes the consumer's access pattern on `d2` from `Untiled` (`[0, 4096)`) to `Tiled(64)` (`[64k, 64(k+1))`). The exact same `align_dim` function automatically produces `ev[cdiv(B, 128), 32]` with `Uniform(1)`, and `lower_mks_to_mkt` places `mkt.event_wait` inside the `k` loop before each tile load.

##### 5. Parametric static deadlock-freedom proofs

- **Why hand-written or single-shape checks miss deadlocks:** On a padded static dimension such as `N = 320`, `T_p = 64`, `T_c = 128` (`G = 128`), interior Events `E0` (`{P0, P1}`) and `E1` (`{P2, P3}`) receive **2** signals, while the final partial Event `E2` (`{P4}`) receives only **1**. Using `trigger = 2` everywhere causes the GPU to hang forever waiting for a nonexistent `P5`.
- **How Obelisk proves safety for every runtime size:** In `mkt`, every `event_signal` carries its affine divisor explicitly as an attribute (`coord = [c0 / d0, c1 / d1]`), and every `mkt.events` declares `Uniform(k)` or `WithTail { interior, tail }`. Before codegen, `verify_mkt_graph` checks algebraically — without an SMT solver — that:
  1. For every Event coordinate (interior *and* tail), the exact number of producer coordinates mapping to it equals its declared trigger count for **all $B \ge 1$**.
  2. Every `store` precedes `event_signal`, every `event_wait` precedes `load`, and the `event_signal → event_wait` graph is strictly acyclic.

*(The one area where MPK currently goes further is global cross-edge fusion across multiple consumers of the same producer, e.g. `RMSNorm → Q, K, V`; Obelisk can recover this cleanly with an $O(\text{edges})$ deduplication pass keyed by `(producer, res_idx, spans, triggers)` without giving up symbolic `B`.)*
