# Improvements to Make

Known shortcomings that are still open.
Each entry says how sure we are.
**Reproduced** means that a test showed it, **read** means that the code says so, and **suspected** means that it still needs a check.

## Correctness

1. **The register budget of a role is only checked for spills** (read).
   Criterion 4 asks for a check after the build. `Model.kernels()` asks the driver for the registers and the local memory of each kernel, and the GPU tests fail on a spill.
   That number is what the kernel is launched with, not what a role needs, so nothing compares it with the budgets yet.
   In the graphs with a 40-register service warpgroup (MLP and SwiGLU in the tests), `ptxas` reports C7507: it ignores `setmaxnreg`, because the code needs more than 40 registers there. They run without spilling, but every thread keeps the registers it was launched with. The decode graphs are not affected. No test sees such remarks, because they come from the assembler, and only the GPU's driver has one here. For the same reason no test on a laptop would notice that a larger model spills again: on 27 December 2026 the `ptxas` of CUDA 13 was run by hand on Qwen3-1.7B, Qwen3-8B and Llama 3.2 1B and 3B, at batch sizes 1 to 128, and found none. With the kernels of 28 December 2026 it spills 4 to 12 bytes in a few of the separate kernels of Qwen3-1.7B at batch 16 and of Llama 3.2 1B at batch 4 and 16 on Blackwell, although they use at most 80 registers. The megakernels do not spill.
2. **The mkt verifier cannot tell a graph input from an output** (suspected), so it accepts an in-place update of an output. The signature of `mkt.graph` would have to say which is which.
3. **The thresholds of the benchmark's check are estimates.** It fails if a predicted token's logit is more than 2.0 below HuggingFace's best one, or if more than 0.5% of the positions miss the margin. Both numbers need a run on a GPU to be calibrated (`bench/harness/reference_tokens.py`).
4. **Llama-3.2-3B and Qwen3-8B are tested less than the smaller models.** Llama 3.2 1B and 3B match HuggingFace on an H100 at batch sizes 1, 4 and 16, but no GPU has run the current kernels of Qwen3-8B.
5. **On a B200, only the decode graphs of two models and the small test graphs have run** (27 December 2026). Qwen3-1.7B and Llama 3.2 1B matched HuggingFace at batch 1, 4 and 16. Other tile sizes and page counts than theirs were only assembled. The kernels in which the Tasks of an SM overlap, those that multiply few rows without tensor cores, and the current attention are younger than that run, so no B200 has run them.
6. **The timeline aligns the clocks of SMs with one straight line per SM, which is too coarse for a whole model.** On Qwen3-1.7B (H100, 27 December 2026) the clock rate differed between groups of SMs and changed during a step, and merges seemed to start up to 11 us before their parts were done. Times within one SM are off by a few percent at most, but the spans of kernels and the bandwidth over time are not reliable to better than that. The shared timer advanced by 32 to 128 ns, so reading it in every Task would be enough. Recording made a step 2.5 to 6.6% slower since the Tasks of an SM overlap, and less than 1% before. Why it costs more now is not known.
   The stamp right after the barrier that ends a Task came up to 4 us too early, and it is not known why. The analysis ends a Task at its last other stamp instead, so a `store` time leaves out the barrier itself. Parts of a split Task stamp `STORED` after a barrier too, so the check of the clocks may miss an error.
   In a Task with two consumer warpgroups only the first is recorded, and the loads of attention are not told apart from its arithmetic.
7. **The benchmark does not record clocks or throttling**, and its warm-up has a fixed length instead of lasting until the times are stable.

## Performance

Only the first item, item 9 and the start of item 10 are measured. A timeline (engine `obelisk-profile` of the benchmark) is the way to find out which of the others matter. The first group is about SMs or bandwidth, and is where a gain is most likely.

1. **Weights do not flow between two kernels.** On an H100 at batch 1, HBM is close to its limit while a kernel of Qwen3-1.7B streams, but not from the last page of one kernel to the first page of the next: the epilogue, the store, a merge if there is one, the wait for the input and the latency of the first page follow one another. The next kernel's weights do not depend on that input, so they could be loaded before it is there. The first attempt did not make a step clearly faster. A second one, `early_weight_loads`, is on for Blackwell and off for Hopper. It is not measured on either.
   Idle SMs matter less than they seem to: gate-and-up leaves 36 of them without a Task and still reads about 3.1 of 3.35 TB/s ([TileSelection](../compiler/dialects/dialect-mks/docs/TileSelection.md) §3.5). The QKV kernel of Llama-3.2-3B has 80 Tasks with one weight tile per step. By the same estimate that is 5.2 MB on their way where about 7 MB are needed, so there it may matter (suspected).
2. **Small-batch WGMMA padding (`BM = 64` at `B = 1..16`).** Hopper `m64n64k16` pads 1–16 rows to 64, wasting 75–98% of `smem_a` (64 KB across 4 stages) and tensor-core work. Transposing small-batch GEMMs (`C^T = B^T @ A^T`) to `m64n8k16` / `m64n16k16` (or a warp-specialized TMA GEMV for `B = 1`) would shrink `smem_a` and accumulators by 4–8×.
3. **Tuning constants that were never swept:** `group_m = 8`, `loads_in_flight` (8 on Hopper, 16 on Blackwell), `max_split_k = 8`, `max_split_kv = 16`, `max_split_argmax = 64`, `min_argmax_cols = 2048`, the budget of 168 registers for small batches, and the pause of 64 ns between polls of an Event. See also issue 23.
4. **A transpose with two readers that do not fuse is copied through HBM** (suspected). It is folded only into elementwise readers.
5. **Two kernels that share only an input are not fused**, so the input is read twice (issue 23).
6. **The tied embedding is held twice**, about 0.62 GB. This costs memory, not time (issue 22).
7. **Reading a buffer on the host copies it back to the device** (suspected). It affects only the init step.
8. **A flat kernel loads inputs that it does not use.** Kernels with a stream axis skip them.
9. **Llama-3.2-3B may have become slower at batch 4** (suspected). On one H100 (27 December 2026) commit `abeb449` took 3.678 ms per token and `9ff7017` 3.416 ms, with one launch of each. Two launches of the same kernels differed by up to 3.3% that day, although the repetitions within a launch agreed to 1%, so single launches cannot settle smaller differences. If it is confirmed, the first suspect is the SM on which a merge runs: `9ff7017` moved merges to SMs that the next kernel leaves idle, and the merges of attention are four times as many at batch 4 as at batch 1.
   The overlap of Tasks, the split of argmax and the single signal per row were also measured only together. With all changes, `abeb449` took 2 to 12% less time per token than `268ac20` on Qwen3-1.7B and Llama 3.2 1B.
10. **Blackwell: nothing is tuned, and a step uses little of the bandwidth** (measured on one B200, 27 December 2026, 64 prompt and 1024 decoded tokens). Qwen3-1.7B took 1.862, 2.101 and 2.717 ms per token at batch 1, 4 and 16, and Llama 3.2 1B 1.179, 1.200 and 1.537 ms. That is 21 to 27% of what reading weights and KV cache at peak bandwidth would allow.
   - Attention did not get faster with a larger GPU. In the last step of Qwen3-1.7B at batch 16, with a context of 1088, it took 58 us per layer, about half of the step, and nearly all of that was arithmetic. At batch 1 it was 15 us. The attention kernel has since been rewritten to work on a window of tokens and to load the first one before it waits. No NVIDIA GPU has run that version, so its gain is not known.
   - At batch 1 the average SM has no Task for 34% of a step and waits for pages, first loads or inputs for another 29%. Weights are read at 1.9 TB/s on average, of 8.
   - The down projection of the MLP, whose Tasks are split along K, spans 30 to 35 us per layer, of which an SM computes 3 to 4.
   - Up to 8 rows, products no longer use tensor cores or Split-K, which should remove most of the two points above. This is not measured. The limit of 8 rows, `max_tile_n = 64` and the 16 pages of a ring were never swept. The weights then arrive in rows of 32 bytes or more; whether HBM delivers those at full speed has to be measured.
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
