# Documentation

These documents explain Obelisk from first principles: the problems, the ideas, and the algorithms.
They avoid file and function names.
For the exact rules of an IR, see the specifications at the end.

## Reading order

**Background**

1. [Preliminaries](./preliminaries/Preliminaries.md): fusion, data hazards, and the difference between values and buffers.
2. [GPU Architecture](./preliminaries/GPUArchitecture.md): the parts of a GPU that the compiler makes decisions about.
3. [Register Spilling](./preliminaries/RegisterSpilling.md): what happens when a thread runs out of registers, and how to notice.
4. [Runtimes](./runtime/Runtimes.md): how one SM tells another that data is ready.

**The system**

5. [Design](./Design.md): the decisions that every megakernel compiler has to make.
6. [Front End](./frontend/Frontend.md): how a model becomes a graph.
7. [The Compiler Pipeline](./compiler/Pipeline.md): one small program, followed through every level.

**The compiler, level by level**

8. [mkg](./compiler/01-mkg/mkg.md): whole-tensor math.
9. [Algebraic Rewrites](./compiler/01-mkg/AlgebraicRewrites.md): moving a normalization past a matrix product.
10. [mkf](./compiler/02-mkf/mkf.md): kernels as iteration spaces.
11. [Structural Fusions](./compiler/02-mkf/StructuralFusions.md): which operations can share a kernel, and why.
12. [mks](./compiler/03-mks/mks.md): tiles, Tasks, and how finely to wait.
13. [mkt](./compiler/04-mkt/mkt.md): the task graph, with Events between SMs and roles inside them.
14. [mkgen](./compiler/05-mkgen/mkgen.md): from the task graph to one GPU program.

**On a Mac**

15. [The GPU of a Mac](./apple/Hardware.md): how it differs from a data center GPU, in numbers.
16. [Compiling for a Mac](./apple/Design.md): why its path through the compiler is another one, and why the result is correct.

**Results and related work**

17. [Benchmarking](./benchmarking/Benchmarking.md): what is measured, why in this way, and what the numbers do not say.
18. [Results](./benchmarking/Results.md): how fast each supported model decodes, next to other engines.
19. [Performance Choices](./performance/Choices.md): what we do to be fast, why, and how sure we are that it helps.
20. [MegaKittens](./prior-work/MegaKittens.md): notes on a related system.

**What comes next**

21. [Improvements to Make](./Improvements.md): known gaps, and everything that could still make kernels faster.

If you have little time, read 2, 7 and 14.

## Specifications

These define each IR exactly: operations, types, and the rules that the verifiers check.

| Dialect | Specification | More |
| ------- | ------------- | ---- |
| `mkg` | [Design](../compiler/dialects/dialect-mkg/docs/Design.md) | [Algebraic rewrites](../compiler/dialects/dialect-mkg/docs/AlgebraicRewrites.md) |
| `mkf` | [Design](../compiler/dialects/dialect-mkf/docs/Design.md) | [Fusion rules](../compiler/dialects/dialect-mkf/docs/FusionRules.md) |
| `mks` | [Design](../compiler/dialects/dialect-mks/docs/Design.md) | [Tile selection](../compiler/dialects/dialect-mks/docs/TileSelection.md), [Event planning](../compiler/dialects/dialect-mks/docs/EventPlanning.md), [Phase derivation](../compiler/dialects/dialect-mks/docs/PhaseDerivation.md) |
| `mkt` | [Design](../compiler/dialects/dialect-mkt/docs/Design.md) | |

The vocabulary (Task, Event, Role, Channel, ...) is defined in [CONTEXT.md](../CONTEXT.md).
