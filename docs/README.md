# Documentation

These documents explain Obelisk from first principles: the problems, the ideas, and the algorithms.
They avoid file and function names.
For the exact rules of an IR, see the specifications at the end.

## Reading order

**Background**

1. [Preliminaries](./preliminaries/Preliminaries.md): fusion, data hazards, and the difference between values and buffers.
2. [GPU Architecture](./preliminaries/GPUArchitecture.md): the parts of a GPU that the compiler makes decisions about.
3. [Runtimes](./runtime/Runtimes.md): how one SM tells another that data is ready.

**The system**

4. [Design](./Design.md): the decisions that every megakernel compiler has to make.
5. [Front End](./frontend/Frontend.md): how a model becomes a graph.
6. [The Compiler Pipeline](./compiler/Pipeline.md): one small program, followed through every level.

**The compiler, level by level**

7. [mkg](./compiler/01-mkg/mkg.md): whole-tensor math.
8. [Algebraic Rewrites](./compiler/01-mkg/AlgebraicRewrites.md): moving a normalization past a matrix product.
9. [mkf](./compiler/02-mkf/mkf.md): kernels as iteration spaces.
10. [Structural Fusions](./compiler/02-mkf/StructuralFusions.md): which operations can share a kernel, and why.
11. [mks](./compiler/03-mks/mks.md): tiles, Tasks, and how finely to wait.
12. [mkt](./compiler/04-mkt/mkt.md): the task graph, with Events between SMs and roles inside them.
13. [mkgen](./compiler/05-mkgen/mkgen.md): from the task graph to one GPU program.

**Results and related work**

14. [Benchmarking](./benchmarking/Benchmarking.md): what is measured, why in this way, and what the numbers do not say.
15. [Results](./benchmarking/Results.md): how fast each supported model decodes, next to other engines.
16. [MegaKittens](./prior-work/MegaKittens.md): notes on a related system.

**What comes next**

17. [Improvements to Make](./Improvements.md): known gaps in correctness and performance.

If you have little time, read 2, 6 and 13.

## Specifications

These define each IR exactly: operations, types, and the rules that the verifiers check.

| Dialect | Specification | More |
| ------- | ------------- | ---- |
| `mkg` | [Design](../compiler/dialects/dialect-mkg/docs/Design.md) | [Algebraic rewrites](../compiler/dialects/dialect-mkg/docs/AlgebraicRewrites.md) |
| `mkf` | [Design](../compiler/dialects/dialect-mkf/docs/Design.md) | [Fusion rules](../compiler/dialects/dialect-mkf/docs/FusionRules.md) |
| `mks` | [Design](../compiler/dialects/dialect-mks/docs/Design.md) | [Tile selection](../compiler/dialects/dialect-mks/docs/TileSelection.md), [Event planning](../compiler/dialects/dialect-mks/docs/EventPlanning.md), [Phase derivation](../compiler/dialects/dialect-mks/docs/PhaseDerivation.md) |
| `mkt` | [Design](../compiler/dialects/dialect-mkt/docs/Design.md) | |

The vocabulary (Task, Event, Role, Channel, ...) is defined in [CONTEXT.md](../CONTEXT.md).
