# Obelisk

A general-purpose **GPU megakernel compiler** for tensor programs. Python front-end (plus a Rust
one) → multi-dialect compiler in Rust on [Pliron](https://github.com/vaivaswatha/pliron)
(an MLIR-like framework) → emits **Mojo** source for kernels and runtime → `mojo build` does
the final GPU codegen.

## How to work with me

- **Work at the level of a top ML-compiler / GPU-kernel engineer.** Before you propose a design,
  check how the strongest current systems solve the same problem: MLIR (Linalg, Transform,
  NVGPU), Triton / Gluon, CUTLASS / CuTe, ThunderKittens, FlashAttention-3/4, Mirage / MPK, TVM,
  Halide, and the literature on equality saturation and polyhedral methods. Recommend the
  best-known approach, not the first one that works, and say where it comes from and how we
  differ. If our design is behind the state of the art, say so. If you're unsure what is
  current, say that and search instead of guessing.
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

- **Inter-SM — MPK's tGraph:** cross-SM dependencies form a graph of Tasks and Events (atomic
  counters in global/L2 memory), so there are no whole-GPU barriers.
- **Intra-SM — HazyResearch mk-v2:** warp specialisation (loader / consumer / storer roles with
  explicit register budgets) and paged shared memory, so data movement, math and the switch
  between ops overlap.
- **Pipeline shape — Modular MAX GraphCompiler:** mkg / mkt / mkgen mirror MO / MAP / MOGG. We
  skip KGEN / POP / MLRT, because emitting Mojo hands lower-level codegen to the Mojo compiler.

## Design criteria (use these to judge every IR decision)

1. **Progressive lowering, no raising:** each lowering only discards information. No pass has to
   rediscover structure that an earlier level already had (e.g. fuse ReLU into the epilogue
   while MatMul is still a named op, not after it has become loops).
2. **Semantics separate from schedule:** the math does not depend on SM placement, tile size or
   pipeline depth. A schedule may change results only by reassociating floating-point
   reductions; any other difference is a bug.
3. **Explicit asynchrony:** starting a transfer, doing unrelated math and waiting are separate
   steps. An async op returns a token and the wait consumes it. No implicit barriers.
4. **Role isolation by construction:** SSA values never cross role boundaries; roles share data
   only through channels. Each role also declares a register budget, but the IR cannot
   guarantee it (the downstream assembler decides register counts), so it is validated after
   the build.
5. **Provable safety and progress:** a static verifier proves race freedom and deadlock freedom
   before codegen, for every value of the symbolic sizes. To keep that decidable: pages are
   linear (used exactly once, moved through channels), channels have static push/pop rates
   (synchronous dataflow), and the event graph is acyclic with static trigger counts.
6. **Static fast path, isolated dynamism:** static paths emit no runtime branches or lookups on
   shapes or routing. Dynamic control flow (e.g. MoE routing) stays inside isolated regions.
7. **Hardware-faithful, not hardware-locked:** every mkgen op is defined by its semantics and
   has a documented lowering to TMA, mbarrier and WGMMA/tcgen05. Instruction names and PTX
   quirks appear only in the target layer.
8. **Measurable:** each hero workload has a baseline (cuBLAS or separate kernels). Tile size,
   pipeline depth and warp counts stay visible as tunable parameters, not constants baked into
   passes.

When criteria conflict, correctness (2 and 5) wins. For any other conflict, name both criteria
and ask me.

## Pipeline: `mkg → mkt → mkgen → target → Mojo`

- **mkg:** whole-tensor math, symbolic shape verification, algebraic folding. Type:
  `mkg.tensor<[B, 4096], f16, gpu:0>`; each dim is a static int or a symbol.
- **mkt:** loop-nest form for tiling and fusion (e.g. ReLU into the MatMul epilogue), before any
  SM schedule is fixed. Scope still open.
- **mkgen:** megakernel execution on a **target-neutral** abstract machine (below).
- **target layer** (name TBD): all target-specific decisions: GPU architecture, runtime choice,
  possibly splitting the megakernel into smaller kernels. Everything above it stays
  architecture-agnostic. Scope still open; build it only when a real target forces a choice.
- **Mojo emitter:** target-layer IR → `.mojo` source.

**mkgen V1 abstract machine** (working names, not final):

- Unit of work: a **Task** that runs on one SM, reads N input tiles and writes M output tiles.
- Cross-SM sync: `!mk.event`, an atomic counter in global/L2 memory.
- Intra-SM: isolated `mk.role` blocks (loader / consumer / storer), each with an explicit warp
  count and register budget. Roles talk **only** through bounded FIFO ring buffers
  (`!mk.channel`) of paged SMEM slots (`!mk.page`).
- **Shape rule:** global HBM tensors may be dynamic/symbolic. SMEM and register tiles are
  always static.

## Hero workloads (in order)

1. **MatMul → ReLU → MatMul** (2-layer MLP), _current_: tiling, epilogue fusion, SMEM
   pipelining, cross-SM events.
2. **RMSNorm → MatMul**: mixed fusion (memory-bound reduction + compute-bound GEMM).
3. **2-expert MoE**: dynamic routing, data-dependent shapes.

Don't generalise past what the current hero workload needs unless a later one clearly requires
it.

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
- When you write tests for me, say which ones you considered and left out, and why.

## Repo notes

- Rust crates live under `compiler/` (`dialects/common`, `dialects/dialect-mkg`, `mkgen`). The
  Python front-end goes in `obelisk/`, the Mojo runtime in `runtime/`.
- The Rust toolchain is pinned in `rust-toolchain.toml`. Mojo/MAX nightly is installed through
  pixi: use `pixi run mojo …`.
- Run `cargo clippy --all-targets` and `cargo fmt` before considering Rust work done.
