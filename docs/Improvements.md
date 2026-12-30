# Improvements to Make

Known shortcomings that are still open, and ideas that could make kernels faster.
Each entry says how sure we are.
**Reproduced** means that a test showed it, **read** means that the code says so, and **suspected** means that it still needs a check.

## Correctness

1. **The register budget of a role is only checked for spills** (read).
   Criterion 4 asks for a check after the build. `Model.kernels()` asks the driver for the registers and the local memory of each kernel, and the GPU tests fail on a spill.
   That number is what the kernel is launched with, not what a role needs, so nothing compares it with the budgets yet.
   In the graphs with a 40-register service warpgroup (MLP and SwiGLU in the tests), `ptxas` reports C7507: it ignores `setmaxnreg`, because the code needs more than 40 registers there. They run without spilling, but every thread keeps the registers it was launched with. The decode graphs are not affected. The tests see such remarks and spills only with `OBELISK_PTXAS` ([README](../README.md#build-and-test)), and only in small graphs, so none would notice that a larger model spills again. On 27 December 2026 the `ptxas` of CUDA 13 was run by hand on Qwen3-1.7B, Qwen3-8B and Llama 3.2 1B and 3B, at batch sizes 1 to 128, and found none. The Blackwell kernels of 28 December 2026 were assembled for the same 1.7B model at batch 1 and 16 and for Llama 3.2 1B at batch 4 and 16, and none spills. Two layers of Qwen3-8B at batch 16 do, on Blackwell: four products as kernels of their own, whose threads get 40 registers, spill one register each. Its megakernel does not. **Two layers are not enough to look at**: all 24 layers of GPT-OSS 20B in one megakernel spill a few registers that two layers do not, 4 bytes at batch 4 and 32 at batch 16 on Hopper, and 28 at batch 16 on Blackwell (29 December 2026). In the assembled code most of them are used once per layer. At batch 16 on Hopper, one is also read twice in each round of four loops that wait for pages. On the H100 these spill the same bytes, and on the B200 the driver reports none. What they cost was not measured.
2. **The thresholds of the benchmark's check are estimates.** It fails if a predicted token's logit is more than 2.0 below HuggingFace's best one, or if more than 0.5% of the positions miss the margin. Both numbers need a run on a GPU to be calibrated (`bench/harness/reference_tokens.py`).
3. **Llama-3.2-3B and Qwen3-8B are tested less than the smaller models.** The kernels of 28 December 2026 match HuggingFace on Qwen3-1.7B on both GPUs. Those of Llama 3.2 1B and 3B match it on an H100, at batch 1, 4 and 16 with 2304 tokens per sequence (29 December 2026). On a B200 only older ones of 1B were checked. The small Llama graph of the tests passes on both GPUs. No GPU has run the current kernels of Qwen3-8B.
4. **On a B200, few shapes have run.** Qwen3-1.7B and GPT-OSS 20B matched HuggingFace at batch 1, 4 and 16 on 29 December 2026, and Llama 3.2 1B on 27 December with older kernels. The small test graphs pass, some with more Tasks than SMs and one that streams the attention cache in parts. Other tile sizes and page counts were only assembled.
5. **Tiny products with a bias spill on Blackwell.** With 4 rows of a few hundred columns, as in the small graph of GPT-OSS, separate kernels spill 8 bytes on a B200. The products of real models do not, and neither does the megakernel of that graph. So `test_megakernels` checks for spills only in megakernels.
6. **GPT-OSS 20B matches HuggingFace, but not in every token.** On both GPUs, 98.7% of 3328 predictions at batch 1, 98.6% of 13,312 at 4 and 98.9% of 53,248 at 16 are the same. The others are near-ties, with logits at most 0.81 below the best one. On 29 December 2026 the test graph showed one cause: where two experts score almost the same, rounding decides which one is picked.
7. **On the Mac's GPU, groups of 8 query heads are wrong with 4 or more tokens at a time**, with older kernels too. On NVIDIA GPUs the same kernels pass. We take it for the fault of the Metal compiler that `structured_kernels.mojo` describes for wide heads, because one and two tokens at a time are right and nothing else differs. It is not proven.
8. **Some times of the timeline are not what they seem.** Every Task now reads the shared timer, so the clocks of SMs are aligned piece by piece, and no merge seems to start before its parts are done. The timer advances by 32 ns, and times are no more precise than that. Recording made a step of GPT-OSS 20B 2 to 5% slower on an H100.
   The stamp right after the barrier that ends a Task came up to 4 us too early, and it is not known why. The analysis ends a Task at its last other stamp instead, so a `store` time leaves out the barrier itself. Parts of a split Task stamp `STORED` after a barrier too, so the check of the clocks may miss an error.
   In a Task with two consumer warpgroups only the first is recorded, and the loads of attention are not told apart from its arithmetic.
9. **A sum along a row also adds the zeros after the end of the row** (read). A page has 128 steps, and the last one of a row, or of a part of a split product, may reach past the end. If the summed function is not zero at zero, the sum is wrong. All our models sum squares, and nothing refuses other functions yet.
10. **The Mac target has run on one machine.** An M4 Max with 32 cores matched HuggingFace on Llama 3.2 1B and 3B, Qwen3-1.7B and GPT-OSS 20B, and MLX on Qwen3 0.6B, 4B and 8B, Llama 3.2 3B, Qwen3 30B-A3B and Qwen3.8 27B in 4 bits. Dory 2.0 has no released implementation to compare with, so its reference is our own PyTorch version of NVIDIA's definition. Other chips are refused if they are older than an M3, and untested otherwise. Its attention does not run on any other GPU, so an error there would not show elsewhere.

## Performance

Everything that could make a megakernel faster and is not done yet: passes, better tiles, constants to tune, and larger projects.
What we did choose, and why, is in [Performance Choices](./performance/Choices.md).

When an idea is built, move it there with what was measured.
When it is rejected, move it to [What we decided against](./performance/Choices.md#what-we-decided-against) with the reason.

Here **measured** means that a GPU run showed the loss, which does not say how much of it the idea would win back.
**Estimated** means that a calculation with measured numbers gives the gain.
An idea has to follow from sizes and structure, never from the name of a model.

### Overview

The order within a group is by expected gain. The order of work is not decided.
Marks say who does something similar: *MK* is [MegaKittens](./prior-work/MegaKittens.md), *SG* is SGLang with the kernels that it uses, and *MAX* is Modular's engine.
[What SGLang and MAX do](#what-sglang-and-max-do) lists the ideas of these two in one place.

| Idea | Helps | How sure | State |
| --- | --- | --- | --- |
| **Between kernels** | | | |
| [Overlap two kernels on an SM](#overlap-two-kernels-on-an-sm) (MK, SG, MAX) | small batches | loss measured | idea |
| [Shorter handovers on Blackwell](#shorter-handovers-on-blackwell) | small batches, B200 | loss measured | idea |
| [Events for parts of a split](#events-for-parts-of-a-split) (MK) | split products | suspected | idea |
| [Let the data say that it is ready](#let-the-data-say-that-it-is-ready) (SG) | every Task that waits | suspected | idea |
| [Merge parts without HBM](#merge-parts-without-hbm) (SG) | split products and attention | suspected | idea |
| [Share uneven Tasks at run time](#share-uneven-tasks-at-run-time) | sequences of different lengths, experts | loss measured | issue 30 |
| **Tiles** | | | |
| [The last projection on Blackwell](#the-last-projection-on-blackwell) | small batches, B200 | loss measured | idea |
| [Few rows at batch 16 on Hopper](#few-rows-at-batch-16-on-hopper) (MK) | batch 8 to 16, H100 | suspected | idea |
| [Keep SMs from idling on Blackwell](#keep-sms-from-idling-on-blackwell) | small batches, B200 | loss measured | idea |
| [Choose sizes with a cost model](#choose-sizes-with-a-cost-model) (SG, MAX) | everything | suspected | idea |
| [Stream the other axis](#stream-the-other-axis) (MK) | few rows, un-rewritten norms | suspected | idea |
| [Norms that every Task computes again](#norms-that-every-task-computes-again) | few rows, products after a norm | loss measured | idea |
| [Constants that were never swept](#constants-that-were-never-swept) (SG, MAX) | everything | suspected | needs a GPU |
| [Batch sizes with an upper bound](#batch-sizes-with-an-upper-bound) | batches of changing size | suspected | idea |
| **Attention** | | | |
| [Three small savings](#three-small-savings-in-attention) (MK) | attention | others' numbers | idea |
| [Fewer registers for all attention](#fewer-registers-for-all-attention) | attention | suspected | needs a GPU |
| [Tensor cores for more shapes of attention](#tensor-cores-for-more-shapes-of-attention) | attention at batch 16 | loss measured | done for Hopper with 8 query heads per KV head; idea for others |
| [Short caches for sliding windows](#short-caches-for-sliding-windows) | memory | calculated | idea |
| **Rewrites and fusion** | | | |
| [Weigh shared-stream fusion](#weigh-shared-stream-fusion) | small batches | suspected | issue 23 |
| [More normalizations past a product](#more-normalizations-past-a-product) | other models | suspected | idea |
| [Several reductions in one kernel](#several-reductions-in-one-kernel) | norms that are not rewritten | suspected | idea |
| [Producers with several readers](#producers-with-several-readers) | graphs with branches | suspected | idea |
| [Clean up the graph](#clean-up-the-graph) | other models | suspected | issues 3, 12, 15 to 17 |
| **Memory** | | | |
| [Products that read a transposed weight](#products-that-read-a-transposed-weight) | 0.62 GB | reproduced | issue 22 |
| [Reuse buffers](#reuse-buffers) | memory, perhaps L2 | suspected | planned in `mkt` |
| **Blackwell hardware** | | | |
| [Pairs of SMs](#pairs-of-sms) (SG, MAX) | large tiles, shared loads | suspected | idea |
| **Mixture of experts** | | | |
| [Group rows by expert](#group-rows-by-expert) (MAX, vLLM) | experts at batch 4 and more | loss measured | done for Hopper; idea for Blackwell |
| [Sum the experts inside the last product](#sum-the-experts-inside-the-last-product) | experts | suspected | idea |
| [Faster arithmetic for 4-bit weights](#faster-arithmetic-for-4-bit-weights) | experts, both GPUs | loss measured | idea |
| **On a Mac** | | | |
| [Waits only for what is needed](#waits-only-for-what-is-needed) | small batches | suspected | idea |
| [Eight rows with 4-bit weights](#eight-rows-with-4-bit-weights) | batch 8 | loss measured | idea |
| [Scales for 128 weights](#scales-for-128-weights) | Qwen's own 4-bit files | loss measured with MLX | idea |
| [Task sizes for other Macs](#task-sizes-for-other-macs) | other chips | suspected | needs the machines |
| [Split attention by its current length](#split-attention-by-its-current-length) | short contexts | measured | idea |
| [Load 4-bit weights faster](#load-4-bit-weights-faster) | startup | loss measured | idea |
| [Weights for each loop](#weights-for-each-loop) | models with loops | estimated | idea |
| **Larger projects** | | | |
| [A graph for the prompt](#a-graph-for-the-prompt) | time to the first token | known gap | design proposed |
| [Speculative decoding](#speculative-decoding) (SG, MAX) | small batches, all models | estimated | issue 32 |
| [Fewer bytes per token](#fewer-bytes-per-token) (SG, MAX) | the limit itself | estimated | idea |

One [open question](#llama-32-3b-at-batch-4) and the [order that we suggest](#a-suggested-order) are at the end.

### What SGLang and MAX do

This comes from reading the code of SGLang 1.0.1, FlashInfer 0.7.7 (whose kernels SGLang uses) and MAX (commit `30aec89`, newer than the version we benchmarked).
We ran none of it for this comparison, and their numbers are for their kernels.
The order weighs the likely gain for small batches against the effort.

| | What they do | Who | Our entry |
| --- | --- | --- | --- |
| 1 | Load weights before the input is ready, but only for shapes where it pays | MAX by shape, SGLang | [done](./performance/Choices.md#load-the-weights-before-the-input-is-ready) |
| 2 | Start the next step before the host has read the last token | both | [done](./performance/Choices.md#start-the-next-step-before-the-host-has-the-last-token) |
| 3 | Let the data itself say that it is ready | SGLang, between GPUs | [Data as signal](#let-the-data-say-that-it-is-ready) |
| 4 | Merge split sums inside an SM or a cluster | SGLang | [Merges](#merge-parts-without-hbm) |
| 5 | Choose kernels by measuring them | both | [Cost model](#choose-sizes-with-a-cost-model), [sweeps](#constants-that-were-never-swept) |
| 6 | Let work of two kernels share an SM | both | [Overlap](#overlap-two-kernels-on-an-sm) |
| 7 | Compute one tile with a pair of SMs | both | [Pairs](#pairs-of-sms) |
| 8 | Tell L2 to drop weights first | both | [done](./performance/Choices.md#l2-drops-weights-first) |
| 9 | Weights and caches in 8 bits | both | [Fewer bytes](#fewer-bytes-per-token) |

Neither has what a megakernel gives us: their next kernel waits until the whole one before is done, and our Tasks wait only for the tiles that they read.

**SGLang's times may hide faster kernels.**
On a B200 at batch 1 it takes 1.260 ms for Llama 3.2 1B with 16 layers and 1.280 ms for Qwen3-1.7B with 28, and a slower CPU made the latter 1.583 ms.
So its host is probably the limit, not its kernels.
*First step:* time only the GPU part of one of its steps, before we conclude anything about whose kernels are faster. Its server records one through `/start_profile`, which it refuses with 403 when started without an admin key.

### Between kernels

On an H100 at batch 1, memory is close to its limit while a kernel of Qwen3-1.7B streams.
It is not between the last page of one kernel and the first page of the next:

```text
SM   ... stream k0 | epilogue | store | (merge) | wait for x | first page of k1 | stream k1 ...
                   └───────────────── few or no bytes on their way ─────────────┘
```

In a recorded step at batch 1, with tiles for few rows and early loads, SMs waited 23% of the time for inputs, had no Task for 17% and waited 9% for first pages.
This is the largest loss that we know of.

#### Overlap two kernels on an SM

Early loads start when an SM reaches the next kernel.
They could start sooner, while the consumer still computes the last kernel, because its first pages are free by then.
MegaKittens does this for all of its kernels: a page that one instruction frees is filled by the next one.
There it happens at run time.
We would plan it: the compiler knows when each page is last read, so it can place the pages of two neighbouring families in the pool such that they don't collide.

It needs three things that we don't have:

- a plan of SMEM by lifetime, instead of a layout of its own for each family,
- roles that go on to the next family independently of each other,
- a proof that this does not deadlock, since a page can now wait for a Task of another family.

Registers have to be watched, because values of two families are alive at once.
[Early loads](./performance/Choices.md#load-the-weights-before-the-input-is-ready) are the simple part of this idea, and are done.
They showed that more is not always better: more than 6 pages, or the pages of two products at batch 16, made a step slower on an H100.
So this idea needs a limit on the bytes on their way, and nobody knows yet what that limit follows from.
For small batches, such decisions are now made in `mkgen`, which knows the pages but not the order of Tasks. Moving the schedule of few rows into `mks` first would put the plan where the verifier sees it.
MAX found the same for its own kernels: it [records for which shapes early loads pay](https://github.com/modular/modular/blob/30aec897270c00b3b7bc170343e2c6c69153fc2e/max/kernels/src/linalg/gemv.mojo#L1428).

The gains of a norm and the tables of rotary embeddings are read-only too, and could also be loaded early.

#### Shorter handovers on Blackwell

A recorded step of Qwen3-1.7B on a B200 shows where the time goes after the last page of weights (medians, in microseconds):

| Part of the handover | Batch 1 | Batch 16 |
| --- | --- | --- |
| Finish the product | 0.1 to 0.3 | 0.2 to 0.3 |
| Compute the epilogue and store, gate and up projections | 1.5 | 1.9 |
| Compute the epilogue and store, other products for few rows | 0.2 to 0.3 | 0.2 to 0.6 |
| Wait until others can see the result, and signal | 0.5 to 1.0 | 0.5 to 0.7 |
| In the next Task: load `x` once the Event has fired | 0.7 to 0.9 | 0.7 to 1.2 |

So the store itself is cheap, and two things are not:

- **The fence and the load of `x`**, together 1.3 to 1.9 us for each of the 112 products. Storing and signalling finished parts of a tile early would hide the first, and [reading the data as the signal](#let-the-data-say-that-it-is-ready) would merge the two.
- **The epilogue of the gate and up projections**, which takes over 1 us longer than others for 48 columns. Over 28 layers that is about 35 us of a step. The recording ends one step before the barrier and the next one after two, so it does not say what is slow.

*First step:* one more time stamp between the two barriers of that epilogue.

#### Events for parts of a split

A part of a split product reads only some columns of `x`, but waits until all of `x` is there.
It could wait only for the Tasks that produce its columns.
For that, the parts must begin where tiles of the producer begin.

It helps only where products are split.
With tiles for few rows only the down projection still is, so little is left to win at small batches.

#### Let the data say that it is ready

Today a result takes several trips: store the tile, wait until others can see it, signal the Event, see the Event, load the tile.
A consumer could instead read the tile until it no longer contains a value that no result can have, such as a special NaN.
A negative zero would not do: a product of weights and inputs can round to it.
Seeing the data and loading it would then be one read.

SGLang's megakernels for large models do this between GPUs.
Doing it between SMs would be our extension, and it touches correctness.
The verifier proves the order of Tasks through Events, so it needs a new rule for when a buffer is reset, or a value of the last step could be taken for a new one.
Results would also have to be kept from containing the special value.
On Qwen3-1.7B the handovers add up to very roughly 0.3 ms of a step, and part of that overlaps loads.

#### Merge parts without HBM

The parts of a split product or of attention go through HBM and an Event before they are merged.
Two shorter ways exist:

- **Inside one SM**, warps take different steps and add up through SMEM. This helps where the arithmetic of a Task is too slow, and not where SMs are missing.
- **Inside a cluster** of up to four SMs, all send their part to the first, which merges and stores. This needs clusters in `mkt`, as [pairs of SMs](#pairs-of-sms) do.

The parts can still be added in a fixed order, so results don't change from run to run.
The state of attention can be merged in the same way.

#### Share uneven Tasks at run time

A [fixed rule](./performance/Choices.md#a-fixed-rule-for-which-sm-runs-which-task) says which SM runs which Task.
It fits as long as the Tasks of a family take about the same time.
They don't if the sequences of a batch have different lengths, because each row of attention is cut into the same number of parts.
They also would not if [rows were grouped by expert](#group-rows-by-expert), and Tasks for empty rows of a batch are not needed at all.

Three ways to share the work better, from the smallest change to the largest (issue 30):

1. Keep the rule, but skip empty rows and cut long rows into more parts. Attention already divides the real length of a row, only the number of parts is fixed.
2. Let free SMs take the next Task of an uneven family from a shared counter. Tasks and Events stay the same, but the argument that nothing deadlocks has to be checked again.
3. Put a scheduler on the GPU, if the first two are not enough.

**Measured** on an H100 on 29 December 2026 at batch 16, with the workloads `equal` (all prompts have 960 tokens) and `mixed` (2048, 1024, 512 and 256, which is 960 on average):

| | Equal | Mixed |
| --- | --- | --- |
| Qwen3-1.7B, ms per step | 2.660 | 3.294 |
| of it, one layer of attention | 33 us | 50 us |
| of it, an average SM waits for inputs | 210 us | 735 us |
| GPT-OSS 20B, ms per step | 14.188 | 14.897 |

The last two rows of Qwen3-1.7B are from the recorded step, which took 2.548 and 3.029 ms.
The arithmetic of attention is the same in both. So for Qwen3-1.7B, uneven rows cost about 0.5 ms of a step, or a fifth.

### Tiles

#### Few rows at batch 16 on Hopper

Batch 1 and 4 have [tiles for few rows](./performance/Choices.md#few-rows-tasks-are-as-wide-as-it-takes) on an H100, and batch 16 still has 64 rows and 64 columns.
Plain arithmetic is too slow for 16 rows.
Blackwell swaps the operands there, so that tensor cores compute 16 columns, and Hopper's tensor cores could do the same.
The limit of 7 rows follows from a formula that was fitted on a B200, and only 1 and 4 rows were timed on an H100.

*First step:* the swapped product for one kernel at batch 16.

#### The last projection on Blackwell

On a B200 it reads at 5.3 to 5.8 of 8 TB/s, with five Tasks per SM that each wait until the one before is done.
General tiles of 128 columns overlap, but were 3 to 13 us slower.
Tasks for few rows that overlap have not been tried.

#### Keep SMs from idling on Blackwell

Widths are multiples of 16 columns, because a read transfers at least 32 bytes.
Most products then have 128 Tasks, and 20 of 148 SMs have none until the last projection.
Whether this costs time depends on how many bytes the others have on their way.
Tasks of unequal width, or splitting only some of them, would use these SMs.
The Stream-K method divides the steps of all columns evenly among all SMs, so that one SM may end a column and begin the next. It leaves none idle, but needs merges at the borders.

*First step:* compute the bytes on their way for each product, as in [Tile selection](../compiler/dialects/dialect-mks/docs/TileSelection.md), §3.5.
The same check is due for the queries, keys and values of Llama 3.2 3B on an H100: 80 Tasks have about 5.2 MB on their way, where about 7 are needed.

#### Choose sizes with a cost model

Today, tile sizes come from a rule with two cases and from a few limits that were fitted to single products.
A model of the time of a Task could choose them for every kernel, with constants that are measured once per GPU:

```text
time = max(start + latency of the first page, input ready) + rest of the loads + epilogue + store + merge
```

The compiler would list the tiles that the hardware allows, drop those that don't fit into registers or SMEM, and take the fastest.
It should choose sizes and splits, not SMs, because the [fixed rule](./performance/Choices.md#a-fixed-rule-for-which-sm-runs-which-task) leaves little to win there.
A short run on the GPU could then try the best few and remember the winner for each shape.
SGLang [times candidate kernels](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/layers/quantization/unquant.py#L677) for few rows that way when it starts.
MAX ships tables of shapes that were swept, and falls back to a rule for others.
A table of shapes inside the compiler would be the wrong way, because it only covers the models that were measured.

For small batches, larger tiles don't mean more arithmetic per byte: each weight is used once per row, whatever the tile.
So the model has to be about latency and bytes on their way.

#### Stream the other axis

A Task for few rows keeps a slice of `x` and streams steps of the summed axis.
It could instead keep all of `x` and stream *columns* of the weights.
Each group of columns is then finished on its own, so it can be stored early, while the next one loads.
That would shorten the handover to the next kernel.

This works for any contraction in which the small operand fits into SMEM next to the pages, and the large one has an axis that the small one does not have.
`mks` would need a second loop inside a stream step.
An RMSNorm that was not moved past its product could then share the kernel too, since `x` stays and can be read twice.

#### Norms that every Task computes again

All Tasks of a product after an RMSNorm add up the squares of the same rows, 80 of them for the queries, keys and values of GPT-OSS 20B.
Skipping three quarters of that work (with wrong results) made a step at batch 16 on an H100 about 1 to 3% faster (30 December 2026: 5588 us, against 5641 to 5774 with it).
[Spreading it over more threads](./performance/Choices.md#what-we-decided-against) did not help.
The kernel in front could add up the squares once instead, while it computes the elements.
The Tasks would then wait for one number per row more. That is a choice about fusion, so it concerns all models.

#### Constants that were never swept

| Constant | Now | What it trades |
| --- | --- | --- |
| Rows of a group of Tasks | 8 | sharing in L2 against waiting for the same tile. It changes nothing up to batch 64, where a product has one row of tiles. |
| Tokens per warp in attention | 8 on Hopper, 16 on Blackwell | bytes on their way against registers |
| Most parts of a product | 8 | busy SMs against the merge. With the tiles for few rows, 4 gives the same kernels for Qwen3-1.7B and GPT-OSS 20B at batch 1, 4 and 16. |
| Most parts of attention | 16 | the same. 8 made no clear difference at batch 1 on an H100, for Qwen3-1.7B (1614 and 1654 us against 1669 and 1657 in two starts) and GPT-OSS 20B (2651 against 2654). |
| Most parts of the search for the best token | 64 | the same. 32 made no clear difference at batch 1 and 4 on an H100, measured twice. |
| Fewest columns of such a part | 2048 | latency against reading |
| Registers of the service warps, small batches | 168 | attention against consumers |
| Pause between looks at an Event | 64 ns | late waiters against load on L2. 8 ns did not help on a B200. |
| Pages per input | 4 for general tiles, up to [6 for few rows](./performance/Choices.md#few-rows-at-most-6-pages-of-weights) | bytes on their way against SMEM. Only the 6 was swept, also for 4-bit weights. |
| Widest load of few rows, and size of their pages | derived | the number of loads against their size |
| Limits for long columns | 256 steps, 1024 elements | loading against arithmetic |

Sweep them on kernels alone first, which takes seconds, and then the best few on a whole step.
Starts of the same program differ by up to 3.3%, so a difference smaller than that needs several starts.
Fixed clocks would help, but RunPod does not let us set them (`nvidia-smi -lgc` is refused).
The weights must not be in L2 when a kernel is timed alone, because they never are in a real step.

A number to test against: FlashInfer finds that reads from HBM [stop getting faster at about 96 KB on their way per SM](https://github.com/flashinfer-ai/flashinfer/blob/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08/flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py#L30), and that latency limits them below that.
This is more than the 54 KB per SM that we computed for a B200 with a latency of 1 us.

#### Batch sizes with an upper bound

The compiler knows a batch size exactly or not at all.
If it does not know it, it chooses the tiles for large batches and splits nothing, which is slow for a small batch.
An upper bound would often be enough.
With tiles of 64 rows, every batch from 1 to 64 is one row of tiles, so the number of Tasks of a product is known even though the batch size is not.
Attention is the exception, because its Tasks depend on the number of rows.
A few programs, such as for up to 1, 4 and 16 sequences, could then serve batches whose size changes.

### Attention

#### Three small savings in attention

The authors of MegaKittens report what single changes to their attention gained on Llama 3.2 1B, from a base of about 1640 tokens per second:

- one store for all heads instead of one per head: 40 tokens per second,
- one multiplication less per score: 16,
- loads of 16 bytes from SMEM: 15.

These are their numbers for their kernel.
Ours is built differently, so check first which of them apply.

#### Fewer registers for all attention

With 8 query heads per KV head, a warp [multiplies its window in parts](./performance/Choices.md#many-query-heads-per-kv-head-multiply-a-window-in-parts) and replaces each value right after its use. That takes far fewer registers.
Models with fewer query heads still do both for the whole window, because their kernels were measured that way.
With parts, they may have room for a larger window, and so for more loads on their way.

#### Tensor cores for more shapes of attention

On Hopper, attention to long caches [runs on the tensor cores](./performance/Choices.md#hopper-long-caches-with-8-query-heads-per-kv-head-go-to-the-tensor-cores) if 8 or 16 query heads of 64 elements share a KV head.
The 512 tokens from which it is used and the 4 pages of its ring were never swept.
What is open besides:

- **Fewer query heads per KV head**, such as 2 in Qwen3-1.7B and 3 or 4 in Llama 3.2. WGMMA computes at least 8 columns, so the others would be padding. That costs tensor cores nothing that we need, but every page has two barriers for all warps. Whether it pays off has to be measured.
- **Heads of 128 elements**, as in Qwen3. They are two panels of 128 bytes, so each product takes twice as many instructions.
- **Blackwell.** Its tensor cores leave their result in tensor memory, and threads would have to read the scores from there and add up the sums in it.

#### Short caches for sliding windows

A layer whose queries attend to 128 tokens still has a cache with a row for every position.
A ring of 128 rows would do. For GPT-OSS 20B with 4096 positions that saves 12 of the 24 layers' 8 MB per sequence, about 97 MB.
It saves memory and no time, since the kernel reads only the window either way.

### Rewrites and fusion

#### Weigh shared-stream fusion

Kernels that stream the same input are always fused.
That halves the reads of `x`, but with one row `x` is tiny next to the weights.
The fused Task is twice as large, there are half as many, and SMEM has to hold pages of both weights.
Two kernels that share an input and don't stream it are never fused, and read it twice.

The rule needs a switch, a measurement at small batches, and then a cost check (issue 23).

#### More normalizations past a product

The argument that moves the scale of an RMSNorm past a product holds for any factor that is constant along the summed axis.
Candidates, each with its own switch where it changes rounding:

- scales on the columns of the weights, as in quantized weights,
- the denominator of a softmax,
- LayerNorm, whose mean turns into a correction with the column sums of the weights,
- functions that only pass a positive scale on, such as ReLU.

#### Several reductions in one kernel

An RMSNorm on its own reads each row twice: once for the sum and once to scale it.
Both passes run over the same rows, so one kernel could do them and keep the row in SMEM between them.
This matters for norms that no product follows, or whose rewrite is switched off for its rounding.

#### Producers with several readers

A result that two kernels read is stored and loaded again by both.
A kernel with several results could give it to one of them directly and still store it for the other.
Fusion rules would have to check that no cycle appears.

#### Clean up the graph

- Remove operations whose result nobody reads (issue 3), and compute equal expressions once.
- Fold views in a pass of their own, so that every rule sees the same graph (issue 12).
- Reshape, slice and concatenate without copies, by reading and writing parts of a buffer (issues 15 to 17).

Our models contain little of this, so it will matter for others.

### Memory

#### Products that read a transposed weight

A tied embedding is the table of the first lookup and, transposed, the weights of the last projection.
We hold it twice, 0.62 GB for Qwen3-1.7B, for two reasons: `mkt` accepts weights in one layout only, and the gains of the last norm are multiplied into one of the copies.
It costs memory and not time (issue 22).

#### Reuse buffers

Every intermediate tensor has its own buffer.
Two that are never alive together could share one, if the first writer of the new content waits until the last reader of the old is done.
That wait is one more Event, so reuse saves memory and may cost time.
With small batches, these tensors are small, and there is little to save.

### Blackwell hardware

#### Pairs of SMs

Two SMs of a pair can read each other's SMEM and compute one tile together, so that each loads only half of what they share.
Large tiles would load less.
With few rows, all that SMs share is a slice of `x`, which is small, so the gain is probably at large batches.
Neither `mks` nor `mkt` can describe such a pair yet.

### Mixture of experts

#### Group rows by expert

A layer with experts picks a few of them for every row, 4 of 32 in GPT-OSS.
If every pick reads the weights of its own expert, rows that pick the same expert read the same weights again.
Reading weights is what takes the time of a small batch, so this limits how well a batch pays off:

| Batch | Picks | Distinct experts |
|---|---|---|
| 1 | 4 | 4.0 |
| 2 | 8 | 7.1 |
| 4 | 16 | 11.5 |
| 8 | 32 | 17.7 |
| 16 | 64 | 23.4 |

The last column is the mean over the layers of GPT-OSS 20B and the decoded tokens of our benchmark.
At batch 16 more than half of the reads would be repeated, and at batch 1 none.

Sorting the picks by expert and multiplying all rows of an expert at once reads each one once.
MAX does this: it sorts the picks, runs one grouped product per expert, and then restores the order and sums (read in its code, not run).
The size of a group changes with every step, while Tasks and trigger counts are fixed at compile time.
On Hopper we keep a Task per row, and an SM [runs those of an expert together](./performance/Choices.md#hopper-rows-with-the-same-expert-are-computed-together).
That halved a step at batch 16 on an H100. The numbers below are from before.
At batch 16 the experts take about 70% of the time of all SMs, in recorded steps on both GPUs (29 December 2026).
Such a step loads 23.2 GB of weights, and one at batch 1 loads 3.7 GB.
But SMs load only 1.1 to 1.8 TB/s in them, far below what either memory delivers, because threads are busy with the arithmetic.
Grouping helps there, too: a tile is decoded once for all rows of its expert, and tensor cores can multiply several rows at once.
In a [test of the arithmetic alone](#faster-arithmetic-for-4-bit-weights), four rows were 2.8 times as fast that way.

What is open:

- **Blackwell.** Its tensor cores read only SMEM, so threads would write the decoded weights to a second ring of pages. The groups and the division among SMs could stay the same.
- **Weights of 16 bits.** Only 4-bit weights are grouped. We address no model with experts in 16 bits.
- **The balance.** An SM has a whole number of tiles, 5 or 6 of them at batch 16. Dividing pages instead would gain [3 to 4% at most](./performance/Choices.md#what-we-decided-against).
- **The profile** counts the weights of such a kernel once per row, and so shows more bytes than it reads.

On a B200 this is the largest loss of GPT-OSS 20B that we know. On an H100, only vLLM at batch 16 is still faster than we are ([table](../bench/README.md#which-engines-run-gpt-oss-20b)).
vLLM runs the Triton kernels that OpenAI published with the model, which sort the picks by expert and then multiply the rows of an expert together (its log names them, and we read that in the installed code).

#### Sum the experts inside the last product

Each chosen expert writes its result to HBM, and a last kernel adds up the four results of a row and the residual.
One Task could instead go through the four experts of its row, and stream the weights of each into the same sum:
`out[b, n] = sum over s and k of (p[b, s] * y[b, s, k]) * W[ids[b, s], k, n]`.
That saves the last kernel, its wait and four `f32` values of traffic per element of the result.
It needs a stream over two axes, and the weight `p` of an expert has to move from after the product to before it.
There would be a quarter of the Tasks, each four times as long, so at batch 1 it needs a split.

#### Faster arithmetic for 4-bit weights

Threads [decode 4-bit weights and multiply them](./performance/Choices.md#4-bit-weights-stay-4-bits-until-a-thread-multiplies-them) in `f32`, with 4.0 to 4.6 instructions per weight and row.
That is the limit of GPT-OSS 20B, not memory. Recorded steps of 29 December 2026 at batch 1:

| | H100 | B200 |
| --- | --- | --- |
| Gate and up projections of the experts, per layer | 26.5 us | 26.2 us |
| Down projections of the experts, per layer | 13.7 us | 15.8 us |
| They load | 1.3 TB/s | 1.1 to 1.4 TB/s |
| The last projection loads, in 16 bits | 3.0 TB/s | 5.7 TB/s |

The H100 was recorded before [L2 dropped weights first](./performance/Choices.md#l2-drops-weights-first).

To see what the arithmetic alone takes, we ran it on an H100 with pages that already lie in SMEM (29 December 2026).
These are nanoseconds for one page of 128 steps, on all 132 SMs at once:

| Rows and columns | Warpgroups | Threads decode and multiply | Threads decode, WGMMA multiplies | Only the WGMMAs | Only the decoding |
| --- | --- | --- | --- | --- | --- |
| 1 × 96 | 1 | 351 | 377 | 152 | 244 |
| 1 × 96 | 2 | 277 | 249 | 107 | 172 |
| 1 × 192 | 1 | 630 | 690 | 292 | 371 |
| 1 × 192 | 2 | 521 | 476 | 199 | 312 |
| 4 × 256 | 1 | 2386 | 861 | 351 | 576 |

For a page of 96 columns, an SM's share of the memory needs about 260 ns.

- **With one row, the tensor cores do not help** ([measured](./performance/Choices.md#what-we-decided-against) in the whole model, too). Decoding is most of the work.
- **With several rows they do.** Four rows take 2.8 times as long without them, because the weights are decoded once for all rows. So this belongs together with [grouping rows by expert](#group-rows-by-expert), which Hopper does.
- **A second consumer warpgroup** takes 17% to 21% off the time of threads that multiply. It has to fit into the registers of the SM: together with a service warpgroup of 168, each consumer could have 168 instead of 232. Whether that spills is not known.

On Blackwell, the tensor cores read only SMEM, so threads would have to fill a second ring of `bf16` pages, which takes SMEM bandwidth.
A Blackwell GPU can also multiply 4-bit weights itself, with a left operand in 8 bits (MXFP8). That would save the decoding, but rounding `x` to 8 bits changes results, so it would have to be asked for.

*First step:* compile the experts with two consumer warpgroups and look for spills. That needs no GPU.

### On a Mac

[Compiling for a Mac](./apple/Design.md) explains this target, and [the choices](./performance/Choices.md#on-a-mac) say what is already done.

#### Waits only for what is needed

In a megakernel on a Mac, all cores wait for each other between two kernels, so a slow core holds up all others.
On NVIDIA GPUs a Task waits only for the Tasks that it needs.
We have not measured how long cores wait here.

*First step:* record when each core arrives at each wait.

#### Eight rows with 4-bit weights

With Qwen3 8B we are about level with MLX at batches 4 and 8 instead of ahead.
Arithmetic is the limit there, and decoding the weights is a large part of it.
Seven other ways to load, decode and divide the work [gained nothing](./performance/Choices.md#what-we-decided-against) in whole steps.
With one product alone, loads that turn bytes into numbers were 8.5% faster, so something in the real kernels takes that gain away.

*First step:* find out what, by adding the parts of a real kernel to the single product one at a time.

#### Scales for 128 weights

Qwen publishes 4-bit weights in which 128 elements share a scale and an offset. The type `affine4` has one for every 64, so the benchmark repeats them, and a weight takes 4.5 bits instead of 4.25.
On Qwen3 4B we are 1% behind MLX, most likely for that reason. MLX itself took 7.27 ms per token with groups of 128 and 7.64 with groups of 64, which is 5% more, and Obelisk took 7.55 with its groups of 64.
The size of a group would become part of the type, as it changes what a weight is and not how it is scheduled.

*First step:* let `affine4` carry the size of its groups, and time Qwen3 4B again.

#### Task sizes for other Macs

The sizes of tasks were chosen on one M4 Max with 32 cores.
A smaller GPU has less bandwidth for each core or more, so other sizes may be best there.
The M5 has matrix units in its cores, which would help at large batches, and we don't use them.

*First step:* the same sweeps on an M3 or a smaller M4.

#### Split attention by its current length

The split of attention depends on the largest number of tokens that fit in the cache.
Up to a few hundred tokens, no split was 0.3 to 0.5% faster.
The host knows the positions, so it could choose between two lists of dispatches.

#### Load 4-bit weights faster

Loading GPT-OSS 20B on a Mac takes 17 s if its files are in the memory already, and about twice that if not.
More than half goes into bringing the codes into the order of a megakernel, which the Mac then undoes.
A direct way from the checkpoint would save both steps, but the engine would need a second format for these weights.

#### Weights for each loop

In each loop, a layer of Dory 2.0 scales and shifts its input and adds a low-rank projection of it.
All of that is linear, so it could be multiplied into the weights of the next product when they are loaded, once for each loop.
Kernel by kernel, the two products of that projection take about 1.1 ms of 28.1 with 2 loops, so this is the most that it could save.
Every loop after the first would need 1.8 GB more memory, and the rounding would change, so it has to be a rewrite that can be turned off.

### Larger projects

#### A graph for the prompt

On NVIDIA GPUs we feed the prompt token by token, so the first token comes late. [On a Mac](./apple/Design.md#how-a-prompt-is-read) a graph for chunks reads it.
A graph that takes many tokens at once computes far more per byte, so its limit is the tensor cores, and the tiles for large batches fit.
It would not change the time per output token.
It would make the time to the first token, the total latency and the batch throughput comparable with other engines.
A design exists, but we put it aside to work on the steps after the prompt.

#### Speculative decoding

A cheap drafter guesses a few tokens, and one step checks them all. The weights are read once for all of them, and tiles for few rows compute the extra rows cheaply.
How often a guess is right depends on the text and the drafter.
A lookup in the text so far works for every model, some models have trained drafters, and Dory 2.0 can draft with one loop and check with more.

Which position comes next depends on how many guesses were right. If the host decides that, it is back in every step.
So draft, check and acceptance should be one graph and one megakernel, with the number of accepted tokens as an integer on the GPU.
The number of guesses is fixed when compiling, so there is still nothing to branch on.

**Estimated** for a Mac: 8 sequences of Dory 2.0 with 2 loops take 32.4 ms per step and one takes 28.1, so checking 7 guesses should cost about 15% more than one token.
On a Mac the attention for chunks already takes several tokens of a sequence, but it runs as separate dispatches. On NVIDIA GPUs it is missing.
A recurrence changes its state in place, so its state after each guess has to be kept until it is known which ones were right.

*First step:* measure a step with 2 to 16 rows of one sequence, and count on real prompts how many guesses would be right. [Issue 32](https://github.com/gsmyridis/obelisk/issues/32) has the plan and the prior art.

#### Fewer bytes per token

All of the above brings us closer to the limit that the memory sets.
Only two things move the limit:

- **Smaller weights.** With 8 bits per weight instead of 16, a step has half the bytes to read. It changes results, so it is a property of the model and not of a schedule. The compiler takes weights of [4 bits](./performance/Choices.md#4-bit-weights-stay-4-bits-until-a-thread-multiplies-them) for models that are published with them, and no format of 8 bits yet.
- **Several tokens per step,** by [speculative decoding](#speculative-decoding).

### Llama 3.2 3B at batch 4

On one H100, commit `abeb449` took 3.678 ms per token and `9ff7017` 3.416 ms, with one start of each.
Starts differ by up to 3.3%, so this is probably real, but not certain.
The first suspect is the SM on which a merge runs.
The older version chose idle SMs, and at batch 4 attention has four times as many merges as at batch 1.

*First step:* several starts of both on one H100, and one with only the place of the merges changed.

### A suggested order

This is a proposal and not a decision.

1. **[Grouping rows by expert](#group-rows-by-expert) on Blackwell**, where a step of GPT-OSS 20B at batch 16 still reads every pick on its own. On an H100, grouping halved the step.
2. **[Uneven rows of attention](#share-uneven-tasks-at-run-time)**: first more parts for long rows, which needs no scheduler.
3. **The epilogue of the gate and up projections on Blackwell**, which needs one more time stamp.
4. **Llama 3.2 3B at batch 4**, with several starts, and the current kernels of Qwen3-8B.
5. **Overlap of two kernels**, now that early loads have shown that it needs a limit.
6. **Sweeps** of the constants that are left, and then the cost model, which needs their numbers.

## Structure

- Much of the emitted source is the same for every graph: the head of a kernel, the setup of channels, the loops of the roles, the merge of Split-K, the launch functions and the reference loops. It could move to `runtime`. This changes the emitted source, so it needs its own comparison of the PTX.
- The choice of schedule for small batches lives in `mkgen`. It belongs with the scheduler.
- In `mkt` only `mkt.tasks` has a location. An error about an op inside of it does not say which line of the model it comes from, and neither does any error of `mkgen`. Copying the location to every op would make lowering 32 layers to `mkt` 60% slower and the text of the IR much longer, so the errors should look at the op around instead.
- The scan of a row for its largest element is written twice in `runtime/nvidia/argmax.mojo`, for whole rows and for a part of one.
- Attention compiles only with one sequence of steps in front of it: slices of one product, an optional RMSNorm on queries and keys, RoPE, which only the Mac target can do without, and the appends. A model with another norm or with separate products for queries, keys and values is refused. A body of steps in the Task was [considered and rejected](../compiler/dialects/dialect-mkg/docs/Design.md#adr-7-attention-is-several-ops-in-the-graph-and-one-task-on-the-gpu) for now.
- `mkg.slice`, `mkg.rope` and `mkg.cache_append` compile only in front of attention, because no lowering to `mkf` exists for them. So does `mkg.reshape` for NVIDIA GPUs. On a Mac it is another view of the same memory, but no kernel is fused across it.
- Weights of 4 bits (`mxfp4`) and functions of a left operand, such as the gains of a norm that no weight can take, compile only in products with few rows. The templates for tensor cores refuse them.
- Recurrences (`mkg.gated_delta`), sigmoids, chunks of a prompt and weights in the 4-bit format of MLX compile only for a Mac. The compiler for NVIDIA GPUs refuses them.
- A purely elementwise kernel lowers to Stage A but cannot be specialized for warps.
- `mks` accepts several stream axes and several passes over one, which `mkt` cannot lower yet.

## Names left as they are

These appear in IR text or in saved files, so changing them breaks existing files:

- `mkt.gbuffer`, `mkt.alloca`, `mkt.ch_*` and `mkt.decode_attn`, whose Rust types are now `HbmBufferType`, `AllocBufferOp`, `Channel…Op` and `DecodeAttentionOp`.
- `Stage.MKT_STAGE_A` and `MKT_STAGE_B`. `MKT_TASKS` and `MKT_ROLES` would say what the stages contain.
- `threads_per_cta` in the artifact. "CTA" is not in `CONTEXT.md`.
- `mkg.combiner`, `mkf.combiner` and the like, which are one concept with a type in each dialect.
