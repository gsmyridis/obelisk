# Improvements to Make

Known shortcomings that are still open.
Each entry says how sure we are.
**Reproduced** means that a test showed it, **read** means that the code says so, and **suspected** means that it still needs a check.

## Correctness

1. **The register budget of a role is only checked for spills** (read).
   Criterion 4 asks for a check after the build. `Model.kernels()` asks the driver for the registers and the local memory of each kernel, and the GPU tests fail on a spill.
   That number is what the kernel is launched with, not what a role needs, so nothing compares it with the budgets yet.
   In the graphs with a 40-register service warpgroup (MLP and SwiGLU in the tests), `ptxas` reports C7507: it ignores `setmaxnreg`, because the code needs more than 40 registers there. They run without spilling, but every thread keeps the registers it was launched with. The decode graphs are not affected. No test sees such remarks, because they come from the assembler, and only the GPU's driver has one here. For the same reason no test on a laptop would notice that a larger model spills again: on 27 December 2026 the `ptxas` of CUDA 13 was run by hand on Qwen3-1.7B, Qwen3-8B and Llama 3.2 1B and 3B, at batch sizes 1 to 128, and found none. The Blackwell kernels of 28 December 2026 were assembled for the same 1.7B model at batch 1 and 16 and for Llama 3.2 1B at batch 4 and 16, and none spills.
2. **The mkt verifier cannot tell a graph input from an output** (suspected), so it accepts an in-place update of an output. The signature of `mkt.graph` would have to say which is which.
3. **The thresholds of the benchmark's check are estimates.** It fails if a predicted token's logit is more than 2.0 below HuggingFace's best one, or if more than 0.5% of the positions miss the margin. Both numbers need a run on a GPU to be calibrated (`bench/harness/reference_tokens.py`).
4. **Llama-3.2-3B and Qwen3-8B are tested less than the smaller models.** Llama 3.2 1B and 3B match HuggingFace on an H100 at batch sizes 1, 4 and 16, but no GPU has run the current kernels of Qwen3-8B.
5. **On a B200, only the decode graphs of two models and the small test graphs have run** (27 December 2026). Qwen3-1.7B and Llama 3.2 1B matched HuggingFace at batch 1, 4 and 16. Other tile sizes and page counts than theirs were only assembled. Kernels in which several Tasks of one SM overlap have not run on one, because the test graphs have fewer Tasks than SMs.
   Only the two models at batch 16 stream the attention cache through SMEM. No small test graph does, because its cache is too short.
6. **The timeline aligns the clocks of SMs with one straight line per SM, which is too coarse for a whole model.** On Qwen3-1.7B (H100, 27 December 2026) the clock rate differed between groups of SMs and changed during a step, and merges seemed to start up to 11 us before their parts were done. Times within one SM are off by a few percent at most, but the spans of kernels and the bandwidth over time are not reliable to better than that. The shared timer advanced by 32 to 128 ns, so reading it in every Task would be enough. Recording made a step 2.5 to 6.6% slower since the Tasks of an SM overlap, and less than 1% before. Why it costs more now is not known.
   The stamp right after the barrier that ends a Task came up to 4 us too early, and it is not known why. The analysis ends a Task at its last other stamp instead, so a `store` time leaves out the barrier itself. Parts of a split Task stamp `STORED` after a barrier too, so the check of the clocks may miss an error.
   In a Task with two consumer warpgroups only the first is recorded, and the loads of attention are not told apart from its arithmetic.
7. **The benchmark does not record clocks or throttling**, and its warm-up has a fixed length instead of lasting until the times are stable.

## Performance

Only the first item, item 9 and the start of item 10 are measured. A timeline (engine `obelisk-profile` of the benchmark) is the way to find out which of the others matter. The first group is about SMs or bandwidth, and is where a gain is most likely.

1. **Weights do not flow between two kernels.** On an H100 at batch 1, HBM is close to its limit while a kernel of Qwen3-1.7B streams, but not from the last page of one kernel to the first page of the next: the epilogue, the store, a merge if there is one, the wait for the input and the latency of the first page follow one another. The next kernel's weights do not depend on that input, so they could be loaded before it is there. The first attempt did not make a step clearly faster. A second one, `early_weight_loads`, is on for Blackwell and off for Hopper. It is not measured on either.
   Idle SMs matter less than they seem to: gate-and-up leaves 36 of them without a Task and still reads about 3.1 of 3.35 TB/s ([TileSelection](../compiler/dialects/dialect-mks/docs/TileSelection.md) §3.5). The QKV kernel of Llama-3.2-3B has 80 Tasks with one weight tile per step. By the same estimate that is 5.2 MB on their way where about 7 MB are needed, so there it may matter (suspected).
2. **On Hopper, products with few rows are padded to 64.** WGMMA computes at least 64 rows, so at batch 1 to 16 at least 75% of a page of the left operand and of the tensor cores' work is padding.
   Blackwell no longer does this: tiles with few rows are computed in plain arithmetic, or on tensor cores with the operands swapped ([mkgen](compiler/05-mkgen/mkgen.md) §6). Hopper does not use these tiles yet (`few_rows` is not set in its `policy.rs`), and the rule that chooses between the two ways was fitted to a B200.
3. **Tuning constants that were never swept:** `group_m = 8`, `loads_in_flight` (8 on Hopper, 16 on Blackwell), `max_split_k = 8`, `max_split_kv = 16`, `max_split_argmax = 64`, `min_argmax_cols = 2048`, the budget of 168 registers for small batches, and the pause of 64 ns between polls of an Event. See also issue 23.
4. **A transpose with two readers that do not fuse is copied through HBM** (suspected). It is folded only into elementwise readers.
5. **Two kernels that share only an input are not fused**, so the input is read twice (issue 23).
6. **The tied embedding is held twice**, about 0.62 GB. This costs memory, not time (issue 22).
7. **Reading a buffer on the host copies it back to the device** (suspected). It affects only the init step.
8. **A flat kernel loads inputs that it does not use.** Kernels with a stream axis skip them.
9. **Llama-3.2-3B may have become slower at batch 4** (suspected). On one H100 (27 December 2026) commit `abeb449` took 3.678 ms per token and `9ff7017` 3.416 ms, with one launch of each. Two launches of the same kernels differed by up to 3.3% that day, although the repetitions within a launch agreed to 1%, so single launches cannot settle smaller differences. If it is confirmed, the first suspect is the SM on which a merge runs: `9ff7017` moved merges to SMs that the next kernel leaves idle, and the merges of attention are four times as many at batch 4 as at batch 1.
   The overlap of Tasks, the split of argmax and the single signal per row were also measured only together. With all changes, `abeb449` took 2 to 12% less time per token than `268ac20` on Qwen3-1.7B and Llama 3.2 1B.
10. **Blackwell: a step is mostly latency** (measured on one B200, 27 December 2026, 64 prompt and 1024 decoded tokens). Qwen3-1.7B takes 1.271, 1.373 and 1.522 ms per token at batch 1, 4 and 16, and Llama 3.2 1B 0.824, 0.868 and 0.949 ms. Reading the weights of Qwen3-1.7B at peak bandwidth would take 0.43 ms.
   - A product takes 6 to 10 us, of which loading its weights takes 1 to 7. The rest passes between Tasks: storing a result until others can see it takes about 1.1 us, and loading the left operand about 1 us.
   - Attention that streams its cache starts about 3 us later in each layer than its bandwidth explains. Requesting the first pages before the wait for the queries saved only 14 us of 1696 per step, and hung in a small graph for a reason that was not found (`_attend_to_slice` in `attention.mojo`).
   - 20 of 148 SMs have no Task until the last projection, because tiles are multiples of 16 columns and most products then have 128 Tasks.
   - The last projection reads its weights at 5.5 to 5.9 TB/s, of 8. Its SMs run five Tasks each, and a Task fills its ring only when the one before it is done.
   - The two limits on narrow tiles in `policy.rs` lie between a few measured products. Other models may need others.
   - Tiles, depths and `LOAD_COLUMNS` are derived and were never swept.
   - Pairs of SMs do not cooperate (`cta_group::2`), so each loads its own copy of what they share.
   - A tile of 64 rows, which small batches use, keeps the tensor cores half busy. This should not matter as long as memory is the limit.

## Structure

- Much of the emitted source is the same for every graph: the head of a kernel, the setup of channels, the loops of the roles, the merge of Split-K, the launch functions and the reference loops. It could move to `runtime`. This changes the emitted source, so it needs its own comparison of the PTX.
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
- `StructuralFusions.md` calls the rules F1 to F3, the code SF1 to SF3.
- The numbers of the `mks` rules S1 and S4 were reconstructed. Only S2, S3 and S5 were written down.
- `docs/assets/TopologicalOrder.tiff` has 13 MB, and browsers do not show it.
- Unfinished: dead code elimination in the preliminaries, `mkf.kernel` in `mkf.md`, and fusion by successor sets.
