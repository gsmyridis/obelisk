# Improvements to Make

Found while restructuring the repository, and left alone on purpose: the restructuring kept every emitted kernel as it was.
Each entry says how sure we are.
**Reproduced** means that a test showed it, **read** means that the code says so, and **suspected** means that it still needs a check.

## Correctness

### Fix first

1. **Split-K and Split-KV are invisible to the verifier** (read).
   `mkgen` adds the partial results, their counters and the merging Tasks after `verify_mkt_graph` has run.
   The proof that no Task reads too early or waits forever therefore does not cover them, which conflicts with criterion 5.
   The fix is a pass on `mkt` that runs before the verifier.
2. **The benchmark's correctness check can compare very little** (read, and visible in a recorded run).
   It stops at the first near-tie of each sequence. The recorded run compared 127 of 256 tokens at batch size 4, and 584 of 1024 at 16.
   It also reaches 96 positions at most, while the timed runs reach 1088, so long caches are never checked.
   Feeding the reference tokens and comparing every position would fix both.
3. **AR1 gets around its `f16` guard** (reproduced).
   With `mul f32 → cast f16 → cast bf16 → matmul`, the scale is hoisted although `allow_f16` is off, and the unscaled value can overflow in `f16`.
   `linear_users` in `dialect-mkg/src/passes/hoist_scale.rs` looks only at the dtype that the matmul reads.
4. **Register counts are not checked after the build** (read).
   Criterion 4 asks for it. The PTX audit runs before registers are allocated, so it cannot see a spill by the last assembler.

### Checks that are missing

5. **`mkt.decode_attn` accepts wrong operands** (reproduced): the shape and dtype of `cos` and `sin`, the dtype of the caches, and the dtype of the output are not checked. `mkt.gather_rows` accepts `f32` indices. Whether `mkg` rules these out earlier is open.
6. **Two inputs make the compiler panic instead of reporting an error** (reproduced): a kernel whose result has rank 0, such as `add_reduce` over all dimensions (`mkgen/src/target/hopper/policy.rs`), and the text `mkg.attention (x)` with one operand (`dialect-mkg/src/interfaces.rs`). A graph without Tasks may panic too (suspected).
7. **Reservations in the arena and the Event counters are not checked against their size** (read). If the emitter counted too little, kernels would write out of range silently. The check belongs in `_take_arena` and `_take_counters` in `hopper/launch.mojo`. `write_from_f32` does not check lengths either.
8. **`accum_dtype_for` can choose an accumulator narrower than the result** (read), for example `ui32` for `si64`. See `dialect-mkf/src/passes/lower/matmul.rs`.
9. **A schedule of a structured op may carry `wait` or `reuse` clauses** that have no effect and are not refused (read).
10. **The mkt verifier cannot tell a graph input from an output** (suspected), so it accepts an in-place update of an output. `collapsed *= n` in `verify/hbm.rs` could overflow for enormous static grids.

### Smaller

11. The engine's cache key leaves out the GPU when `target_accelerator` is `None` (read). A cache shared by different GPUs would load the wrong library.
12. An installed `_obelisk` wins over `OBELISK_EXT_LIB`, and one that fails to import is skipped silently (read).
13. A register overflow is always blamed on the first Task family (read).
14. The benchmark does not pin the revision of HuggingFace models. It records it.

## Performance

None of this is measured. The first group is about SMs or bandwidth, and is where a gain is most likely.

1. **The gate-and-up kernel of the MLP leaves 36 SMs idle.** It has 96 Tasks for 132 SMs and is not split, because 132 / 96 rounds down to 1.
2. **Tuning constants that were never swept:** `group_m = 8`, `loads_in_flight = 8`, `max_split_k = 8`, `max_split_kv = 16`, the budget of 168 registers for small batches, and the pause of 64 ns between polls of an Event. See also issue 23.
3. **Partial results of Split-KV are read and written one float at a time**, because a header of two floats spoils the alignment. A header of four would allow vector access.
4. **A transpose with two readers that do not fuse is copied through HBM** (suspected). It is folded only into elementwise readers.
5. **Two kernels that share only an input are not fused**, so the input is read twice (issue 23).
6. **The tied embedding is held twice**, about 0.62 GB. This costs memory, not time (issue 22).
7. **Signed `//` and `%` in kernels** cost extra instructions. In one case we counted 7 more in PTX.
8. **Reading a buffer on the host copies it back to the device** (suspected). It affects only the init step.
9. **A flat kernel loads inputs that it does not use.** Kernels with a stream axis skip them.

## Structure

- Much of the emitted source is the same for every graph: the head of a kernel, the setup of channels, the loops of the roles, the merge of Split-K, the launch functions and the reference loops. It could move to `obelisk_rt`. This changes the emitted source, so it needs its own comparison of the PTX.
- The choice of schedule for small batches lives in `mkgen`. It belongs with the scheduler.
- A purely elementwise kernel lowers to Stage A but cannot be specialized for warps.
- `mks` accepts clusters and several stream axes, which `mkt` cannot lower yet.
- A prefill graph would make the time to the first token, the total latency and the batch throughput comparable with other engines.

## Names left as they are

These appear in IR text or in saved files, so changing them breaks existing files:

- `mkt.gbuffer`, `mkt.alloca`, `mkt.ch_*` and `mkt.decode_attn`, whose Rust types are now `HbmBufferType`, `AllocBufferOp`, `Channel…Op` and `DecodeAttentionOp`.
- `Stage.MKT_STAGE_A` and `MKT_STAGE_B`. `MKT_TASKS` and `MKT_ROLES` would say what the stages contain.
- `threads_per_cta` in the artifact. "CTA" is not in `CONTEXT.md`.
- `mkg.combiner`, `mkf.combiner` and the like, which are one concept with a type in each dialect.

## Open points in the documents

- `mkg.md` says that inputs are never changed, but attention updates its caches.
- `AlgebraicRewrites.md`, section 11, gives Split-K to the scheduler. `mkgen` does it.
- `StructuralFusions.md` calls the rules F1 to F3, the code SF1 to SF3.
- The numbers of the `mks` rules S1 and S4 were reconstructed. Only S2, S3 and S5 were written down.
- `docs/assets/TopologicalOrder.tiff` has 13 MB, and browsers do not show it.
- Unfinished: dead code elimination in the preliminaries, `mkf.kernel` in `mkf.md`, and fusion by successor sets.
