# Preliminaries

## Topological Order

Topological order is a linear ordering of the vertices (nodes) of a directed acyclic graph (DAG) such that for every directed edge from vertex `x` to vertex `y`, `x` comes before `y` in the ordering.

![Topological ordering](../assets/TopologicalOrder.png)

## Common Compiler Optimizations

### Dead Code Elimination (DCE)

Dead Code Elimination (DCE) removes computations whose result nobody uses.

```mlir
// Before DCE
v1 = mkg.matmul (x, w) : ...
v2 = mkg.relu (v1)     : ...   // nobody reads v2
v3 = mkg.silu (v1)     : ...
mkg.output (v3)

// After DCE
v1 = mkg.matmul (x, w) : ...
v3 = mkg.silu (v1)     : ...
mkg.output (v3)
```

An op is dead if none of its results is used and it has no side effect, such as a write to memory.
Removing one can make the ops that feed it dead too. Walking the graph backwards, from the outputs to the inputs, finds all of them in one pass, because every reader of a value is then seen before the op that produces it.

In value semantics "nobody uses the result" is a look at the def-use chain. With buffers the compiler would also have to prove that nobody reads the memory that the op writes.

Dead code matters twice in Obelisk. A dead op would become a kernel that reads and writes HBM for nothing. It would also count as a reader of its operands, and since a kernel with two readers is not fused with either, it would prevent the fusion of code that is alive. So `mkf` runs DCE before it lowers and before it fuses.

### Common Subexpression Elimination (CSE)

Common Subexpression Elimination (CSE) is a classic compiler optimisation that finds two identical pure computations and reuses the first result instead of computing it twice.

```mlir
// Before CSE
v1 = mkg.matmul (x, w) : ...
v2 = mkg.matmul (x, w) : ...   // identical op + identical operands
v3 = mkg.add (v1, v2)  : ...

// After CSE
v1 = mkg.matmul (x, w) : ...
v3 = mkg.add (v1, v1)  : ...
```

### Cost Model

In compiler technologies, a **cost model** is a heuristic, quantitative scoring mechanism that estimates the runtime expense (such as execution cycles, memory traffic, cache misses, or power, etc.) and / or code size impact of candidate code transformations, instruction choices, or schedules before -- or instead of -- actually running the compiled program.

Compilers use cost models because:

- Undecidability and NP-hardness: Finding the true optimal instruction schedule, register allocation, sequence of optimisations is generally intractable or undecidable for arbitrary programs. For this reason, some tensor compilers give up Turing completeness which subjects them to Rice's theorem.

There are different types of cost models, like:

- Analytical / Hardware-Roofline Cost Models: Use explicit equations and hardware specs -- such as arithmetic intensity, roofline bounds, cache / SRAM sizes, and memory bandwidth -- to estimate whether a kernel is compute- or memory-bound and roughly how long it will take.
- Learned / Statistical Cost Models (Surrogates): Train models (such as gradient-boosted trees, MLPs, or graph / program neural networks) on features extracted from a schedule or compute graph -- like loop bounds, memory access strides, and tensor shapes -- to predict latency across candidates during search (a classic pattern in autotuning systems).
- Hybrid.

### Autotuning

Autotuning is the automated process of searching over a space of candidate configurations, code schedules, or optimization parameters and empirically measuring their actual performance on the target hardware to find fast implementations.

While a cost model estimates performance without running every candidate, autotuning actually compiles and benchmarks candidate variants on real hardware (often guided by a cost model and search strategy) to find what runs fastest in practice.

Cost models do not require compiling and running the code for every candidate, which makes it faster, but it is only an approximation and can have blind spots.
On the other hand, autotuning is grounded in real hardware measurements but takes a lot of time and compute given the enormous search space and runtime overhead.

## Data Hazards

In compilers and computer science, a **data hazard** is a situation where reordering or overlapping two operations that access the same memory location (or register) can produce the wrong result because at least one of them is a write.

There are three classic data hazards:

| Hazard | Name                                  | Pattern              | Potential Problem                                                                   |
| ------ | ------------------------------------- | -------------------- | ----------------------------------------------------------------------------------- |
| RAW    | Read-After-Write (true dependence)    | `write X -> read X`  | Reader sees stale data instead of newly written value                               |
| WAR    | Write-After-Read (anti-dependence)    | `read X -> write X`  | Writer overwrites `X` before the earlier reader finishes reading the old value.     |
| WAW    | Write-After-Write (output dependence) | `write X -> write X` | The earlier write lands after the later write, leaving the wrong final value in `X` |

## IR semantics

### Value Semantics

In `mkg`, `mkf` and `mks` we use value semantics.
This means that each `mkg.tensor`, `mkf.field` represent an immutable
mathematical value, not a pointer to mutable memory.
This gives the following four properties:

1. Immutability: Operations never mutate their inputs; they read input values and return brand-new result values. `%v4 = mkg.relu(%v3)` does not mutate `%v3`.
2. No aliasing: Two different SSA values cannot secretly overlap in memory. Changing or replacing one value can never corrupt the other.
3. Explicit dependencies: Every data dependency is directly visible in the SSA def-use chain (producer -> consumer). There are no hidden memory dependencies.
4. Referential transparency / purity: Ops have no memory side effects (`SideEffects = false`), so unused values can be deleted (Dead Code Elimination (DCE)), identical expressions can be deduplicated (Common Subexpression Elimination (CSE)), and independent ops can be freely reordered.

In value semantics, every SSA value is written once and never mutated, so WAR and WAW cannot exist; only true dataflow dependencies (RAW) exist and they are explicit SSA edges.

### Buffer Semantics

The alternative to value semantics is buffer semantics (also called memory semantics or reference semantics), like CUDA pointers, C arrays, MLIR's `memref`, or `mkt.gbuffer`s.

```mlir
%h_buf = mkt.alloca : mkt.gbuffer <[128, 64], f16, gpu:0>
matmul(%x_buf, %w_buf, %h_buf) // Mutates %h_buf and returns nothing!
relu(%h_buf, %h_buf)           // Mutates %h_buf in place!
```

The moment you adopt buffer semantics you inherit four hard compiler problems:

1. Aliasing: Could `%x_buf` and `%h_buf` point to the same or overlapping HBM addresses?
2. Hidden memory hazards: Now you have WAR (Write-After-Read) and WAW (Write-After-Write) hazards, not just RAW (Read-After-Write). Notice `relu(%h_buf, %h_buf)` above overwrites `%h_buf` -- if another op still needed the pre-ReLU value, you must schedule carefully or insert a barrier.
3. Side effects everywhere: `matmul(...)` returns no SSA value; its entire effect is mutating memory. Simple DCE / CSE / reordering break without alias analysis and memory-effect analysis.
4. Harder fusion: Fusing `matmul + relu` requires proving `%h_buf` isn't read anywhere else, isn't aliased, deleting the `alloca`, and rewriting memory loads/stores instead of just plugging one SSA value into another.

In buffer semantics, once buffers, SMEM and HBM slots are reused across tasks or pipeline stages, all three hazards appear and must be prevented by synchronization.
