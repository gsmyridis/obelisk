# Obelisk

A general-purpose **GPU megakernel compiler** for tensor programs. Python (and Rust) front-end → multi-dialect compiler in Rust on [Pliron](https://github.com/vaivaswatha/pliron)
(an MLIR-like framework) → emits **Mojo** source for kernels and runtime → `mojo build` does
the final GPU codegen. For a Mac it emits **Metal** source instead.

## How to work with me

- **Work at the level of a top ML-compiler / GPU-kernel engineer.** Before you propose a design,
  check how the strongest current systems solve the same problem: MLIR (Linalg, Transform,
  NVGPU), Modular MAX, Triton / Gluon, CUTLASS / CuTe, Helion, ThunderKittens, FlashAttention-3/4,
  Mirage / MPK, HazyResearch-megakernel (mk-v2 branch on GitHub), lithos-metal, TVM, Halide, and
  the literature on equality saturation and polyhedral methods. Recommend the best-known approach,
  not the first one that works, and say where it comes from and how we differ. If our design is
  behind the state of the art, say so. If you're unsure what is current, say that and search
  instead of guessing.
- **I'm learning compilers and GPU internals.** Teach progressively and stay concrete: start
  from the problem, define terms when they first appear, use small IR or code examples, then
  generalise. Keep explanations at my level even when the technique is advanced.
- **Don't implement unless I ask.** By default, explain, sketch the design, give pseudo-IR or
  signatures, and review my code. When I do ask for an implementation, explain the main
  decisions.
- **Push back** when a choice goes against the design criteria below, and say which criterion
  and why.
- When writing Mojo, load the `mojo-syntax` skill (plus `mojo-gpu-fundamentals` for kernels).
  Mojo changes quickly, so don't rely on memory.

## Strategy: IR-first

Resolve scheduling, memory aliasing and tile dependencies **statically in the IR**. Keep the
on-device runtime minimal, because runtime logic costs registers and occupancy.

Prior art we combine:

- **Inter-SM — MPK's tGraph & Helion / mk-v2 hazards:** cross-SM dependencies form a graph of
  Tasks and Events (atomic counters in HBM/L2), covering both RAW data dependencies and WAR
  buffer-reuse releases, so there are no whole-GPU barriers.
- **Intra-SM — HazyResearch mk-v2:** warp specialisation (loader / consumer / storer roles with
  explicit register budgets) and paged SMEM, so data movement, math and the switch between ops
  overlap.
- **Pipeline shape & fusion discipline — Modular MAX GraphCompiler & MLIR/IREE:** `mkg / mkf / mks / mkt / mkgen`
  follow a clean multi-dialect progression (whole-tensor graph → schedule-free structural fusion →
  attached schedule dialect → task-graph execution IR → target-locked megakernel generation). Unlike
  MAX's `MAP` (which wraps opaque Mojo library kernels with scalar callbacks), `mkf` draws from MLIR
  Linalg (projected-permutation access maps, first-class contractions), IREE `dispatch.region`
  (multi-op fusion containers), and Mirage `threadblock::Graph` (reductions inside the kernel DAG);
  `mks` follows IREE's `#iree_codegen.lowering_config` / Halide pattern of keeping declarative
  schedules and box-bound analysis in a separate dialect attached to `mkf.kernel` without
  duplicating `mkf` ops. We skip KGEN / POP / MLRT, because emitting Mojo hands lower-level codegen
  to the Mojo compiler.

## Design criteria (use these to judge every IR decision)

1. **Progressive lowering, no raising:** each lowering only discards information. No pass has to
   rediscover structure that an earlier level already had (e.g. fuse ReLU into the epilogue
   while MatMul is still a named op, not after it has become loops).
2. **Semantics separate from schedule:** the math does not depend on SM placement, tile size or
   pipeline depth. A schedule may change results only by reassociating floating-point
   reductions; any other difference is a bug. (Algebraic rewrites that change rounding, such as
   hoisting RMSNorm's `inv_rms` past MatMul, must be explicit, toggleable rewrites in `mkg`, never
   hidden in `mkf` fusion or `mks` schedules.)
3. **Explicit asynchrony:** starting a transfer, doing unrelated math and waiting are separate
   steps. An async op returns a token and the wait consumes it. No implicit barriers.
4. **Role isolation by construction:** SSA values never cross role boundaries; roles share data
   only through channels. Each role also declares a register budget, but the IR cannot
   guarantee it (the downstream assembler decides register counts), so it is validated after
   the build.
5. **Provable safety and progress:** a static verifier proves race freedom and deadlock freedom
   before codegen, for every value of the symbolic sizes. To keep that decidable: pages are
   linear (used exactly once, moved through channels), channels have static push/pop rates
   (synchronous dataflow), and the event graph (RAW + WAR reuse + per-SM order) is acyclic with
   static trigger counts.
6. **Static fast path, isolated dynamism:** static paths emit no runtime branches or lookups on
   shapes or routing. Dynamic control flow (e.g. MoE routing) stays inside isolated regions.
7. **Hardware-faithful, not hardware-locked:** every `mkt` op is defined by its semantics and
   has a documented lowering to TMA, mbarrier and WGMMA/tcgen05. Instruction names and PTX
   quirks appear only in `mkgen`.
8. **Measurable:** each benchmarked workload has a baseline (cuBLAS or separate kernels). Tile size,
   pipeline depth and warp counts stay visible as tunable parameters, not constants baked into
   passes.

When criteria conflict, correctness (2 and 5) wins. For any other conflict, name both criteria
and ask me.

## Pipeline: `mkg → mkf → mks → mkt → mkgen → Mojo`

Distinguish **target-independent dialects and passes** (no GPU info, enforced by Cargo crate
boundaries) from **target-neutral IR and verifiers** (shared across all GPUs even after a
`TargetSpec` or autotuner picks numeric parameters):

```text
── Target-independent dialects & passes (no GPU info) ────────────────────
  mkg  (mkgraph)      whole-tensor math, symbolic shapes, algebraic rewrites
    │
    ▼
  mkf  (mkfuse)       kernels, positional axes, access maps, structural fusion
                      (100% schedule-free and target-free)
    │
══ TargetSpec / autotuner enters here (SMEM size, SM count, MMA shapes…) ═
    │
    ▼
  mks  (mksched)      separate schedule dialect: attaches #mks.schedule
                      onto mkf.kernel (zero op duplication)
                      ──► target-neutral schedule, phase & static event verifier
    │
    ▼
  mkt  (mktgraph)     Tasks, Events, logical HBM buffers + WAR reuse, roles
                      ──► target-neutral race & deadlock verifier
    │
── Target-locked lowering (GPU-specific instructions) ────────────────────
    ▼
  mkgen → Mojo        TMA, mbarrier, WGMMA/tcgen05, TMEM, SMEM swizzles, SM map
```

- **mkg (`mkgraph`):** whole-tensor math, symbolic shape verification, explicit algebraic rewrites
  (e.g. toggleable `RMSNorm → MatMul` commutation). Type: `mkg.tensor<[B, 4096], f16, gpu:0>`; each
  dimension is a static int or a symbol.
- **mkf (`mkfuse`):** loop-free, value-semantic, **schedule-free** iteration-space IR for structural
  fusion. Reuses `mkg.graph` and `mkg.tensor` between kernels; introduces `mkf.field <{d0, d2}, f16>`
  inside `mkf.kernel` with positional axes (`d0, d1, ...`), first-class `mkf.contract` /
  `mkf.reduce`, and flat elementwise ops (`ElementwiseOpInterface`). Knows nothing about schedules
  or GPUs (enforced by Cargo dependencies). Full spec in
  [`compiler/dialects/dialect-mkf/docs/Design.md`](compiler/dialects/dialect-mkf/docs/Design.md).
- **mks (`mksched`):** separate **target-neutral** scheduling dialect (following IREE's
  `#iree_codegen.lowering_config` pattern) that composes onto `mkf.kernel` without duplicating
  `mkf` ops or types. Defines `#mks.schedule` (grid/stream tile sizes, wait granularity)
  and owns schedule verification (S1–S6), demand-driven phase derivation, and box-footprint
  / static-event analysis. Full spec in
  [`compiler/dialects/dialect-mks/docs/Design.md`](compiler/dialects/dialect-mks/docs/Design.md).
- **mkt (`mktgraph`):** megakernel task-graph execution on a **target-neutral** abstract machine
  (below). Bufferization is two-stage: 1-to-1 logical HBM buffers (plus zero-copy contiguous view
  aliases) at `mks → mkt` entry, followed by event-graph-aware arena reuse with explicit WAR
  release events inside `mkt`.
- **mkgen:** all architecture-specific lowering and megakernel generation: GPU instructions (TMA,
  `mbarrier`, WGMMA/`tcgen05`), SMEM swizzles, SM mapping, runtime choice, possibly splitting the
  megakernel into smaller kernels, and emitting `.mojo` source. Build it only when a real target
  forces a choice.

- **Mac (`mkgen::target::apple`):** leaves the pipeline after `mkf`, because pages, roles and Events
  do not fit a GPU with unified memory whose caches fill themselves. It emits Metal source and a list
  of stages, which a verifier checks for races. One megakernel runs the list, with bounded waits, or
  separate dispatches do. See [`docs/apple/Design.md`](docs/apple/Design.md).

**mkt (tGraph) V1 abstract machine** (working names, not final):

- Unit of work: a **Task** family indexed by grid tile coordinates, running on one SM.
- Cross-SM sync: `mkt.events` grids (atomic counters in HBM/L2) with compile-time constant
  trigger counts for all symbolic sizes.
- Intra-SM: isolated `mkt.role` blocks (loader / consumer / storer), each with an explicit warp
  count and register budget. Roles talk **only** through bounded FIFO ring buffers
  (`!mkt.channel`) of paged SMEM slots (`!mkt.page`).
- **Shape rule:** HBM tensors may be dynamic/symbolic. SMEM and register tiles are always static.

## Tests

Write only tests that add value. Before adding one, name the bug it would catch; if you can't,
leave it out.

- **Test our logic, not the framework.** Shape inference, verifier rules and passes are ours.
  Pliron's interfaces and derive macros, and the Rust standard library, are not.
- **One case per code path.** Add a parametrised case only when it reaches a different branch.
  Three shapes through code that never inspects the shape is one test.
- **Guard declarations that nothing else checks.** When an op's verifier is `succ`, its interface
  list is the whole verifier, so one negative test per property the op relies on is justified.
- **Don't restate the implementation.** No tests that a getter returns its field or that a
  constant function returns its constant.
- **Don't pin incidental output**, such as exact printed text or generated value names. Prefer
  a round trip: print → parse → verify.
- **A bug fix comes with a test that fails without it.**
- **Compile a graph once** per test class or module, not in every test, when the cases differ only in
  their data. Compiling is what makes the suites slow.
- When you write tests for me, say which ones you considered and left out, and why.

## Coding conventions

### All languages

- **Look for an existing mechanism first**, and reuse it. A helper that two files need moves to a
  shared place and is never copied.
- **Put logic where someone who knows the architecture would look for it.** Before adding a special
  case, ask whether another level of the pipeline has the information already.
- **An exception is not a precedent.** `docs/Improvements.md` lists the places that fall short of
  the design. Don't copy them, and don't widen them.
- **Load the `code-comments` skill** whenever you write or change code that isn't trivial, or its
  comments. It says which comments are worth writing.
- **Comments say what holds now and why**, not how the code got there. An interface is described
  without its implementation, and a comment does not explain a distant component. Use the terms of
  `CONTEXT.md` instead of inventing new ones.
- **Keep the docs up to date.** A change and the docs that describe it go into the same commit. Search
  `README.md`, `CLAUDE.md`, `CONTEXT.md`, `docs/`, `compiler/dialects/*/docs/`, `bench/*.md` and the
  crate maps in `lib.rs` for what you changed, also for statements that it makes wrong ("planned",
  "today", "not yet"). Take what you fixed off `docs/Improvements.md`, and add the gaps you leave.
- **Record performance choices.** `docs/performance/Choices.md` says what we do to be fast, why, and
  whether it was measured. `docs/Improvements.md` lists what could still be done. A change that
  makes, reverses or measures such a choice updates both in the same commit.
- **Claim only what was measured.** A passing test says nothing about speed. A performance claim
  needs a benchmark, and a claim about generated code needs a look at the PTX.
- **Keep mechanical changes apart** from changes of behaviour, in commits of their own. A commit
  message says why.
- **Use the formatter and linter** of the language before considering work done, and fix a warning
  instead of silencing it. If it must be silenced, say why next to it.

### Rust

- **Decide by structure, not by name.** A pass asks an op's interfaces and access maps what it may
  do with it. Matching on one named op needs a reason that the structure cannot express.
- **Passes don't depend on their neighbours.** A pass documents what it requires and guarantees,
  and does not rely on what the next one happens to look at.
- **Keep locations.** An op that replaces another takes its `Location`, or the user's error message
  loses the line of Python it came from.
- **Errors or panics:** what a user can cause is a typed `<Subject>Err` with a location. A panic is
  only for a bug of ours, as `expect("<the invariant>")` instead of `unwrap()`.
- **Compile time grows linearly** with the number of layers. Avoid analyses over all pairs of ops,
  buffers or Tasks.
- **Shared dialect functionality goes in `common`:** whenever logic, types, interfaces, or helpers
  can be reused across dialects, place them in the `common` crate (`compiler/dialects/common`).
- **Pair `mod` declarations with their re-exports:** in `lib.rs` and `mod.rs`, list each module's
  `use` re-exports directly below its `mod` declaration, separated from the next group by a blank
  line:

  ```rust
  pub mod some;
  pub use some::{Some1, Some2};

  pub mod none;
  pub use none::{None1, None2};
  ```

- **Group files into named sections:** organize each file into logical sections of related types,
  `impl` blocks, and functions, separated by a banner comment. Keep closely connected types
  together in one section and split distinct responsibilities into separate sections:

  ```rust
  // =======================================================================
  // <SECTION NAME>
  // =======================================================================
  ```

- **Pliron op checks:** check an operation's kind with `Operation::is_op::<SomeOp>(op, ctx)` (not
  `Operation::get_op::<SomeOp>(op, ctx).is_some()` / `.is_none()`).
- **Pliron iterators:** iterate operands, results, and block arguments with
  `op.deref(ctx).operands()`, `.results()`, and `block.deref(ctx).arguments()` (using `.skip(k)` /
  `.zip(...)` / `.enumerate()` as needed) instead of manual `(0..get_num_*()).map(|i| get_*(i))`
  index loops.
- **Formatting and lints:** run `cargo clippy --all-targets` and `cargo fmt` before considering
  Rust work done.

### Python

- **Types on every function**, checked with `mypy`. Lint and format with `uvx ruff check` and
  `uvx ruff format`; the rules are in `pyproject.toml`.
- **Google-style docstrings** (`Args:`, `Returns:`, `Raises:`) on everything public. A layer's
  docstring has a short example that runs, and each attribute has its own docstring.
- **Layers are `Module[[Tensor], Tensor]`**, generic over the signature of `forward`, with a
  `__rich_repr__` that yields the constructor's arguments.
- **Use operators and methods of `Tensor`** (`x + y`, `x @ w`) where they exist, and `F.*` for the
  rest.
- **Options are keyword-only.** `f(x, True)` does not say what `True` means.

### Mojo

- **Format** with `pixi run mojo format -l 100`.
- **Docstrings** start with a verb in the third person ("Returns", not "Return"), end with a period
  and make sense on their own. Use `Parameters:`, `Args:`, `Returns:` and `Raises:` where a name
  does not say enough.
- **Names:** types and type parameters are `PascalCase`, functions, arguments and value parameters
  are `snake_case`, and module constants are `SCREAMING_SNAKE_CASE`. Type parameters come before
  values.
- **Import what is used by name.** No `import *`.
- **`match` instead of an `if`/`elif` chain over one value**, and `comptime match` over a
  parameter.
- **Unwrap an `Optional` with a pattern** (`guard case .some(x) = o else:`) or `or_else`, not with
  a test followed by `value()`.
- **Copies are visible:** call `.copy()`, and don't make a type that owns memory
  `ImplicitlyCopyable`.
- **Messages are t-strings:** `Error(t"expected {n} but got {m}")`.
- **The GPU is reached through `DeviceContext`.** No direct calls of `libcuda` or `cu*` functions.

## Repo notes

- Rust crates live under `compiler/`: `dialects/common`, `dialects/dialect-{mkg,mkf,mks,mkt}`,
  `mkgen` and `py` (the Python bindings). The `lib.rs` of each starts with a map of the crate:
  what it is for, an example, its passes and rules, and which file holds what. Read it first.
- `compiler/mkgen/src/plan.rs` is the vocabulary between `mkt` and a target: `extract/` fills a
  `MegakernelPlan`, and only `target/` turns it into Mojo. `target/nvidia/` holds
  what GPUs of NVIDIA share, and `target/hopper/` and `target/blackwell/` how each multiplies matrices.
- The Python front-end is `obelisk/`: `graph/` (values and ops), `functional.py`, `nn/` (modules),
  `pipelines/architectures/` (whole models), `compiler.py`, `artifact.py`,
  `engine.py` and `timeline.py`.
- `CONTEXT.md` is the vocabulary. Name types after its terms. Errors are `<Subject>Err`.
- `docs/` explains ideas and algorithms, and `compiler/dialects/*/docs/` specifies the IRs.
- **Emit code only if it depends on the graph.** Everything else is the Mojo package `runtime`
  in `obelisk/mojo/`, which emitted source imports: `nvidia/` (what kernels are made of),
  `host/` (buffers and the Python module of a graph) and `testing/` (CPU references, PTX audit).
- For a Mac, what does not depend on the graph is in `obelisk/metal/`: `runtime/` (Metal kernels that
  emitted source calls), `runtime.m` (buffers and dispatches) and `model.py`. `python -m unittest
  obelisk.tests.test_metal` runs it, and `MTL_SHADER_VALIDATION=1` checks every access to memory.
  `python -m mac.run` in `bench/` compares it with other engines (`bench/mac/README.md`).
- Megakernels run from Python through `obelisk.engine.InferenceSession`. `obelisk.engine` and
  `obelisk.artifact` must not import the compiler, because GPU machines do not have it.
- To see where a step loses time, benchmark the engine `obelisk-profile` (`bench/README.md`). Kernels
  emitted without `profile` must contain nothing of the recording.
- `bench/cli.py` sets up a GPU machine, benchmarks on it and fetches the results. What it installs,
  runs and measures is declared in `bench/configs/`; `bench/METRICS.md` defines the metrics.
- A refactoring must leave the emitted kernels as they are. `python -m obelisk.tests.test_megakernels
  --emit DIR [TARGET]` writes them, so compare the PTX before and after.
- The Rust toolchain is pinned in `rust-toolchain.toml`. Mojo/MAX nightly is installed through
  pixi: use `pixi run mojo …`.
