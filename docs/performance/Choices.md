# Performance Choices

Every choice we have made so far to make a megakernel fast: what we do, why, and how sure we are that it helps.
What we have not done yet is in [Improvements](../Improvements.md#performance).

A choice belongs here if another compiler could reasonably choose otherwise.
When a choice changes, change its entry in the same commit, and keep the reason why the old one was given up.

## How to read an entry

Each entry ends with its evidence:

- **Measured** means that the choice was compared with its alternative on a GPU, and nothing else changed.
- **Measured together** means that the kernels became faster, but several changes were made at once. We don't know the share of this one.
- **Derived** means that it follows from a calculation or from a rule of the hardware. No GPU has compared it with the alternative.
- **Judgement** means that the reason is plausible and nobody has checked it.

Few choices are measured alone.
That is the main weakness of this list, and the [sweeps](../Improvements.md#constants-that-were-never-swept) are the way to fix it.

Times are per generated token (one *step* of the model), at batch 1, 4 and 16 unless an entry says otherwise.
Tables in microseconds are from 28 December 2026, with weights of zero and the median over 1 to 5 starts. Starts of the same kernels differed by less than 1% in the final rounds. Other settings changed between tables, so compare only within one.
[Results](../benchmarking/Results.md) has the full tables and says what each number is worth.

## The one fact behind most choices

To generate a token with a small batch, a model multiplies a few rows by all of its weights.
Each weight is read once and used once per row, so reading takes longer than computing.
The time of a step is therefore at least

```text
bytes of weights and caches / bandwidth of the memory
```

For Qwen3-1.7B at batch 1 that is 1.05 ms on an H100 and 0.44 ms on a B200.
We take 1.6 times as long on the H100 and almost three times as long on the B200.
The rest is time in which too few bytes are on their way.
To keep the memory busy, the bytes on their way at any moment must be at least

```text
bandwidth x latency        about 7 MB on an H100, if a page takes 2 us
```

So a choice for small batches is good if it keeps more bytes on their way, or shortens the moments in which none are.
Making the arithmetic faster helps only where arithmetic is the limit, as in attention at batch 16.

## The program

### One megakernel instead of one kernel per operation

One program stays on every SM and runs all Tasks.
When kernels are launched one by one, each waits until the last SM has finished the one before, and starts with an empty pipeline.
In a megakernel, an SM goes on as soon as the inputs of its next Task are there.

**Measured** on Qwen3-1.7B on an H100, with the same Tasks as separate kernels: 2.108, 2.313 and 2.920 ms instead of 2.290, 2.450 and 3.085, or 5 to 8% less.
The kernels have changed since, and the comparison was not repeated.

A megakernel is not faster by itself: our first one took 16 to 23% *longer* than the separate kernels ([all three runs](../benchmarking/Results.md#megakernel-or-separate-kernels)).
Two costs exist only in a megakernel, and we think that they were the cause:

- **SMs without work asked for it all the time.** Almost no kernel in the 28 layers had more than 48 Tasks. The other 84 SMs went straight on to the last projection and read the counter of its Event in a loop, without a pause, for nearly the whole step.
- **Loaders waited in every stream step**, each time with a fence.

Now [a waiting SM pauses](#fewer-and-cheaper-signals-and-waits), [small batches wait once per Task](#one-wait-per-task-for-small-batches-one-per-stream-step-for-large-ones), and smaller tiles and splits leave fewer SMs without work.
The explanation comes from reading the emitted code. No run has changed only one of these things.

### A fixed rule for which SM runs which Task

Within a family, SM `s` of `S` runs the Tasks `s`, `s + S`, `s + 2S` and so on, and all SMs go through the families in program order.
The rule costs two integer operations.
A queue would need an atomic operation per Task, and a list would have to be read from memory.
The rule also works for any batch size, and it makes the proof that nothing deadlocks short.

The alternative is a search for a better placement.
Tasks of one family take about the same time, so there is little to gain from moving them.
A cost model should choose the sizes of Tasks, not their places.

**Derived.** We have never compared it with a queue.

### Merges get no special place

Merge `i` of a split reduction runs on SM `i`.
We used to choose SMs that the next kernel leaves idle.
But a merge waits for its last part, and what comes next waits for the merge, so an SM that is free earlier only waits longer.
The choice also depended on which kernels are neighbours in one model.

**Derived.** This may have made Llama 3.2 3B slower at batch 4 ([open](../Improvements.md#llama-32-3b-at-batch-4)).

### Tasks are handed out in groups of 8 rows

SMs that run at the same time then read the same weight tile.
HBM delivers it once, and L2 serves the others.
It matters only for grids with several rows, so not for small batches, whose grids have one.

**Judgement** for the number 8. The idea itself follows from how L2 works.

### Layers are a loop, and tensors are found in a table

All layers run the same code, and a table filled before the launch says where each layer's tensors are.
The code of Qwen3-1.7B has 11 functions for 143 Task families.
So the size of the program does not grow with the number of layers, and neither does the time to compile it.
The price is a small read per family, which overlaps the wait for the Event.

**Derived.** The cost of the reads was not measured.

### What depends on the SM is computed again in each family

The compiler below us moves such values out of the loop over the layers, because they are the same in every round.
For one value that is good.
For all families together it occupied up to 74 registers during the whole run, and Llama 3.2 3B and Qwen3-8B [spilled](../preliminaries/RegisterSpilling.md) at batch 1.
Computing them again costs a few cycles.

**Measured** in the assembled code: at most 51 registers stay occupied, and none of our models spills. The time was not measured alone.

### Recording is left out of ordinary kernels

A megakernel can note when each Task runs, but that takes 2.5 to 6.6% of a step.
So it is a separate build, and an ordinary kernel contains nothing of it.

**Measured** on an H100.

## Rewrites and fusion

### Normalize after the product, not before

RMSNorm divides each row by a number that is known only after the whole row has been read.
A product that follows would have to wait for that, and then read the row again.
Scaling a row before or after a product gives the same result, apart from rounding, so the division moves behind the product.
The row is then read once, and both computations share the pass.

This changes rounding, so it is an explicit rewrite that can be switched off.
With `f16` it has to be switched on, because numbers that are not normalized yet may exceed its range.

**Derived** from the memory traffic ([Algebraic Rewrites](../compiler/01-mkg/AlgebraicRewrites.md), §9). Not measured on a GPU.

### Multiply the norm's gains into the weights once

The gains of an RMSNorm scale the columns of `x`.
Scaling the rows of the weights instead gives the same product, and weights don't change, so this happens once, before the first token.
It removes a multiplication and a load from every step.
The price is a second copy of a weight that something else uses too, such as a tied embedding.

Weights of 4 bits cannot take the gains, because 32 of them share a scale while each row has a gain of its own.
There the gains stay on `x`: the threads multiply the copy of `x` in SMEM by them, once, before the product starts.
Each thread has at most 24 of the 2880 elements of a row in GPT-OSS, and the gains are loaded while the kernel still waits for `x`.
The alternative was to do it inside the product, where every thread would repeat it for its own few columns.

**Derived.** It runs in GPT-OSS 20B, but nobody timed the alternative.

### Fuse whatever can share a pass over the same data

Three rules, in this order: a function of the result joins the kernel that computes it, a function of an input joins the kernel that reads it, and kernels that stream the same input become one.
Each saves a round trip through HBM and an Event.
The rules look at the access of the operations and never at their names or at a model.

Kernels that share a stream are always fused when it is legal.
For the gate and up projections this halves the reads of `x`, but it also makes each Task twice as large, and no cost is compared.

**Derived.** The third rule needs a measurement at small batches (issue 23).

### A bias is added in the epilogue, in `f32`

A bias is one value per column, so a Task loads one row of it and adds it to the finished sums.
The sum is still in `f32` there and is rounded once, after the bias, so nothing extra goes through HBM.
The bias is stored in `f32`, so the kernel does not have to widen it. It takes 4 bytes per column instead of 2, next to thousands of weights in each column.

**Derived.** No kernel with a bias has run on a GPU. At the sizes of GPT-OSS's layers (2880 and 5760 columns, 1, 4 and 16 rows) `ptxas` reports no spills.

### A small shared result is computed again by each reader

The RMSNorm in front of a mixture of experts gives one scale per row to two kernels: the router, and the gate and up projections of the experts.
Fusion copies the kernel of the scale into both. This is allowed only if it has no matrix product, and if every tensor that it reads is one that the readers read anyway.
So it costs no trip to HBM, and saves a kernel and a wait before both.

**Derived** from the traffic.

### Experts are chosen through the address of their weights

Each pair of a row and a chosen expert is a row of the result, computed by Tasks of its own.
A Task first reads which expert it works for, and then loads the tiles of that expert's weights.
Nothing else depends on the router: the number of experts per row is fixed, so all Tasks, Events and trigger counts are known at compile time.
It took a new kind of entry in the access maps of `mkf`, and no operation that knows about experts.

What it costs: two Tasks whose rows chose the same expert both read its weights.
At batch 1 there are no such rows. At batch 16 more than half of the reads are repeated.
On Hopper an SM therefore [runs such Tasks together](#hopper-rows-with-the-same-expert-are-computed-together), which the graph does not have to know. On Blackwell that is an [idea](../Improvements.md#group-rows-by-expert).

**Derived.** GPT-OSS 20B runs this way. We chose it over a Task per expert, whose amount of work would be known only at run time.

### Weights of an expert are loaded as soon as the router is done

The down projection waits for two things: which expert, and the hidden values.
The first is known much earlier. So its loader waits for the router alone, fills its pages of weights, and only then waits for the hidden values.
This is [loading early](#load-the-weights-before-the-input-is-ready) as far as it is possible here.

**Derived.** Not compared with loading late.

### Views are folded into their readers

A view changes where an element is found, not its value, so it becomes part of the access of the kernel that reads it.
A transpose is then no Task and no copy, except where the product itself cannot read the weights transposed ([open](../Improvements.md#products-that-read-a-transposed-weight)).

**Derived.**

## Events

### Counters whose place and target are computed

A Task computes the index of its Event from its coordinates, and the number of signals an Event waits for is a constant.
So no table of dependencies is read, and one program works for every batch size.
Each edge between two kernels has one Event to wait for, which may cover slightly more producers than the consumer reads.
We accept that some Tasks wait a little too long for the sake of one short wait.

**Derived.**

### One wait per Task for small batches, one per stream step for large ones

A Task that waits per step can start before its whole input exists.
But each such wait needs a fence that stops all loads that are on their way.
With a small batch, all of `x` is ready at almost the same time, so the fence costs and the early start gains nothing.

With 64 columns per tile and 64 per step, a loader waited in every single step.
When we changed this for small batches, the megakernel went from level with separate kernels, which have no such waits, to 5 to 8% ahead.

**Measured together** with longer steps and more registers for the service warps. Where to switch is **judgement**.

### Fewer and cheaper signals and waits

- An SM signals once for all of its Tasks in a row, which saves a fence and an atomic operation for each of the others.
- An Event that has fired stays fired, so a repeated wait is skipped.
- A waiting SM pauses 64 ns between two looks, because all others would otherwise flood L2.
- The counters of each family start on their own cache line, so that signals to one don't slow the waits for another.

**Measured together**, for the signals. The pause came [together with other tiles](#one-megakernel-instead-of-one-kernel-per-operation). A pause of 8 ns instead of 64 did not help on a B200. The rest is **derived**.

## Tiles

### Large batches: 128 rows, 128 columns, 64 per step

Larger tiles do more arithmetic per byte that is loaded, until registers and SMEM run out.
This tile fills the accumulators of two warpgroups on Hopper, and one multiplication of a B200 at full speed.
Two steps read exactly one tile of the kernel before, so an Event waits for one signal.
A page has 16 KB, and four of them per input fit into SMEM.

**Derived** ([Tile selection](../../compiler/dialects/dialect-mks/docs/TileSelection.md), §3). Large batches have never been timed.

### Small batches: 64 rows, 64 columns, 128 per step

These tiles are for the products that don't get [tiles for few rows](#few-rows-tasks-are-as-wide-as-it-takes).
The tensor cores compute at least 64 rows, so more would only be padding.
Here memory is the limit, so what counts is how many SMs load at once.
The narrowest tile gives the most Tasks.
On a B200, 64 rows keep the tensor cores only half busy, which does no harm as long as memory is the limit.
A step of 128 makes a page of weights 16 KB instead of 8, so there are half as many loads to start and to wait for.

**Measured together** with splits: they made the separate kernels of Qwen3-1.7B on an H100 twice as fast at batch 1 and 4, from 4.787 and 5.069 ms to 2.382 and 2.543. The longer step came later.

### Rows of padding are skipped

At batch 1, 63 of the 64 rows that a tensor core computes don't exist.
The product computes them anyway, but the threads leave them out of the row sums, the epilogue and the store.

**Derived.**

### Not every SM needs a Task

The gate and up projections of Qwen3-1.7B at batch 16 leave 36 of 132 SMs of an H100 idle, and still read about 2.0 to 3.1 of 3.35 TB/s, because the other 96 have 12.6 MB on their way.
Idle SMs cost time only where the others have too few bytes on their way.

**Measured** as a bandwidth in recorded runs.
At batch 1 and 4, where narrower tiles need no tensor cores, a Task for every SM did better ([below](#few-rows-tasks-are-as-wide-as-it-takes)).

### Split a reduction when there are too few Tasks

A product with one row and 2048 columns has 32 Tasks, and 100 SMs would watch.
So the steps of a Task are divided among up to 8 SMs, the cached tokens of attention among up to 16, and the search for the best token among up to 64.
A second phase merges the parts.
This works for any reduction whose partial results can be merged.

The parts go to a scratch buffer and are added in a fixed order.
Adding them to the output atomically would save that buffer, but the result would then depend on which SM comes first.

**Measured together** for the search for the best token. The three limits are **judgement**.

### Few rows: Tasks are as wide as it takes

A tensor core pads one row to 64 and wants 64 columns, which leads to too few Tasks, to splits and to merges.
With few rows, a Task is instead as wide as it takes for every SM to have one.
All of `x` stays in SMEM, and only the weights stream by.
Nothing is split, so there is no merge.
Where that would be wider than 256 columns, every SM gets [several Tasks](#few-rows-whole-rounds-of-tasks).

How the product is computed depends on the GPU:

- **On an H100**, threads multiply up to 7 rows in plain arithmetic. That is how many they manage while the weights arrive, by a formula that was fitted on a B200. Batch 16 keeps the tensor cores and the general tiles.
- **On a B200**, up to 16 rows are computed in plain arithmetic or on the tensor cores with the operands swapped, whichever the formula says is cheaper.

**Measured** on an H100, in microseconds per step with early loads only for these Tasks and up to 16 pages:

| | Batch 1 | Batch 4 |
| --- | --- | --- |
| Qwen3-1.7B, general tiles | 2010 | 2089 |
| Qwen3-1.7B, tiles for few rows | 1838 | 2043 |
| Llama 3.2 1B, general tiles | 1376 | 1334 |
| Llama 3.2 1B, tiles for few rows | 1174 | 1289 |

**Measured together** with early loads and attention by windows on a B200: they took Qwen3-1.7B from 1.862, 2.101 and 2.717 ms to 1.378, 1.749 and 1.807.

### Few rows: whole rounds of Tasks

A product with experts has a matrix of its own for every row, so a Task computes one row, and the columns are cut for each row separately.
We used to divide the columns of all rows together by the SMs, which gives tiles that fit only if a Task could go on in the next row.
At batch 4, GPT-OSS 20B has 16 rows of 2880 columns.
Tiles of 176 columns gave 17 Tasks per row and 272 together: two rounds on the 132 SMs of an H100, and a third one for 8 Tasks, in which all other SMs waited.

Now we count the rounds that the widest tile needs, and then how many Tasks per row fit into them.
Here at most 16 fit, which takes tiles of 192 columns and gives 15 Tasks per row, so 240 in two rounds.
Products whose rows share their weights get the same tiles as before.

**Measured** for GPT-OSS 20B on one H100 on 29 December 2026, in microseconds per step, with the same tokens from both:

| Batch | Columns before | Columns now | Before | Now |
| --- | --- | --- | --- | --- |
| 2 | 176 | 192 | 4242 | 3064 |
| 4 | 176 | 192 | 5831 | 4521 |

At batch 1 and 16 an H100 gets the same tiles as before.
On a B200 they change from 208 to 224 columns at batch 8, and from 256 to 224 at batch 16. That is **not measured**.

### Few rows: at most 6 pages of weights

More pages keep more bytes on their way, so we used to take as many as fit into SMEM, up to 16.
That was slower on both GPUs.

**Measured**, in microseconds per step:

| Most pages | 4 | 5 | 6 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| H100, Qwen3-1.7B, batch 1 | 1717 | 1703 | 1698 | 1707 | 1789 |
| H100, Qwen3-1.7B, batch 4 | 1875 | 1858 | 1860 | 1896 | 1987 |
| H100, Llama 3.2 1B, batch 1 | 1137 | 1127 | 1126 | 1124 | 1163 |
| H100, Llama 3.2 1B, batch 4 | 1226 | 1215 | 1215 | 1213 | 1259 |
| B200, Qwen3-1.7B, batch 1 | 1281 | | 1254 | 1239 | 1289 |
| B200, Qwen3-1.7B, batch 4 | 1371 | | 1348 | 1354 | 1386 |
| B200, Qwen3-1.7B, batch 16 | 1508 | | 1487 | 1500 | 1527 |

For the 4-bit weights of GPT-OSS 20B it matters less: at batch 1 on an H100, at most 4, 6 and 8 pages took 2667, 2651 and 2689 us (29 December 2026).

The reason is not known.
It is not the size of the pool, which could have left too little of the SM's memory to its cache: 8 pages in a pool as large as for 16 were as fast as in their own.

### 4-bit weights stay 4 bits until a thread multiplies them

GPT-OSS publishes the weights of its experts in the format MXFP4: 4 bits per weight, and a scale of one byte for 32 of them.
Reading weights is what takes the time of a small batch, and this is 0.53 bytes per weight instead of 2.
At batch 1, the experts of all 24 layers are 1.27 GB per step instead of 4.78, which an H100 reads in about 0.4 ms instead of 1.4.
So the pages hold the 4-bit form, and nothing is unpacked in HBM or in SMEM.

How they are stored follows from how a kernel reads them:

- **Codes and scales of 128 steps lie together**, as 17 rows of 32-bit words. A stream step is one copy, and needs no second ring for the scales.
- **A word has 8 consecutive steps of one column.** A thread computes 4 columns, so one load of 16 bytes brings it 32 weights.
- **Decoding takes one rotation and one mask.** The 3 bits of a magnitude, put at the right place of an `f32`, are the number itself, up to a factor that is the same for all codes. The factor and the scale are applied once per 32 weights, to the sum.
- **The bits of a word are mixed for that.** An `f32` has its sign at bit 31 and these three at 22 to 24, but a code has its four bits side by side. So each word is packed such that a rotation brings all four bits of a code to their places at once. This works for 6 of the 8 codes, and the other two take a second rotation.
- **Codes that follow each other lie 16 bits apart.** So one rotation and one mask also decode two codes at once, into two numbers of `bf16` in one register, which is what [tensor cores](#hopper-rows-with-the-same-expert-are-computed-together) take. For `f32` it costs nothing: the assembled loops for a B200 have as many instructions as with the order before.

Threads compute these products unless rows are computed together, also on a B200 at batch 16, where tensor cores would take over with 16-bit weights.
A thread computes as few columns as 128 threads need to cover the tile, at most 4. For the 96 and 192 columns of GPT-OSS at batch 1 that is 3, because with 4 a quarter of the threads would have no work.

**Measured together** for GPT-OSS 20B on one H100 on 29 December 2026, in microseconds per step, with real weights and the same tokens from both:

| Batch | 1 | 4 | 16 |
| --- | --- | --- | --- |
| Codes side by side, 4 columns per thread | 3215 | 10678 | 21115 |
| Mixed bits, 3 or 4 columns per thread | 2642 | 6215 | 13658 |

The assembled loop has 4.0 to 4.6 instructions per weight and row, and had 5.8 before.
Arithmetic is still the limit, not memory ([idea](../Improvements.md#faster-arithmetic-for-4-bit-weights)).
With one row per Task, the tensor cores of Hopper [did not help](#what-we-decided-against).

### Hopper: rows with the same expert are computed together

At batch 16, the rows pick 64 experts in each layer of GPT-OSS 20B, but only about 23 different ones.
So an SM of an H100 takes all Tasks that need the same tile of the same expert, reads that tile once, and multiplies up to 8 rows by it.

- **Nothing changes in the IR.** There is still one Task per row, with the same Events and trigger counts, and the proof that the program cannot race or hang allows any assignment of Tasks to SMs. Only the assignment now depends on the router. Every SM works it out alone and by the same rule, so the SMs exchange nothing.
- **Every SM gets the same share.** All tiles of all groups are numbered, and an SM takes consecutive ones, so it mostly keeps the left operand.
- **Tensor cores multiply, threads decode.** With several rows per tile, decoding is done once for all of them. WGMMA takes the decoded weights from registers, so they never go back to the SM's memory. No weight is rounded: a scale is a power of two, and `obelisk.mxfp4.pack` refuses scales outside `2^-65` to `2^61`. Those of GPT-OSS 20B are `2^-12` to `2^9`.
- **The left operand is reordered instead of the weights.** WGMMA fixes which thread holds which steps, and in the stored order a thread would use half of each word that it loads. A sum does not depend on the order of its steps, so each thread takes whole words, and the left operand is written once per group in the order that fits.
- **Both warpgroups multiply.** The service warpgroup has nothing else to do here, and has enough registers.
- **[Extra threads load](#hopper-extra-threads-load-the-weights-of-shared-experts).**
- **Tiles have 96 columns.** That is where the arithmetic is about as fast as an SM's share of the memory, which is 48 weights per ns:

| Columns | 64 | 96 | 128 |
| --- | --- | --- | --- |
| ns for a page of 128 steps per warpgroup, both computing | 193 to 209 | 249 | 320 to 345 |
| Weights per ns and SM | 42 | 49 | 50 |

**Measured** alone, on an H100 on 29 December 2026, with pages that already lie in SMEM. 4, 8 and 16 rows took nearly the same.
In the model, 96 columns were not compared with others.

**Measured together** with attention to [long caches on tensor cores](#hopper-long-caches-with-8-query-heads-per-kv-head-go-to-the-tensor-cores), for GPT-OSS 20B on an H100, in ms per token, for prompts of 128 and 2048 tokens. Before and after ran on different machines of the same kind (29 and 30 December 2026). The last column also has the extra threads and what came with them:

| Batch | Before | Both | With extra threads |
| --- | --- | --- | --- |
| 1 | 2.38 / 2.45 | 2.35 / 2.45 | 2.37 / 2.43 |
| 4 | 4.51 / 5.01 | 3.98 / 4.10 | 3.61 / 3.71 |
| 16 | 13.55 / 14.96 | 6.48 / 6.85 | 5.32 / 5.63 |

It applies to 4-bit weights that each row picks for itself, if an SM would otherwise get more than one Task. So GPT-OSS at batch 1 and 2 keeps its kernels, and so does every model without experts.

### Hopper: extra threads load the weights of shared experts

A warp that multiplies rows with the same expert is busy for a whole page. While it also issued the loads, a free page waited until the warp had finished the one it was working on.
So a megakernel with such products gets a third warpgroup. Two of its warps each fill the ring of one multiplying warpgroup, and do nothing else.

All threads then have to share the registers of the SM: 3 warpgroups of 168 instead of 2 with 168 and 232.
That is the most that fits, because each of the SM's 4 schedulers has 512 registers per lane for its 3 warps.
All other Tasks of the megakernel run with the smaller budget, too, and spill no more than before.
Megakernels without such products keep their two warpgroups.

Two smaller changes came with it:

- **The rows are sorted into groups with bit masks**, in one pass, because all threads wait for that in every layer.
- **A split product may have a shorter last part.** Before, the number of steps had to be divisible by the number of parts, and the router with its 23 steps was not split at all. A product that waits for an Event in the middle of its steps is still divided evenly.

**Measured** for GPT-OSS 20B on one H100 on 30 December 2026, in microseconds per step with a prompt of 128 tokens. The tokens stayed the same:

| | Batch 4 | Batch 16 |
| --- | --- | --- |
| Before | 4167 | 6862 |
| With sorting by bit masks and shorter last parts | 4050 to 4123 | 6355 to 6470 |
| With the extra threads, too | 3731 | 5641 to 5774 |

Qwen3-1.7B took as long as before on the same machine: 1.613 / 1.718 and now 1.615 / 1.714 ms at batch 1, and 1.941 / 3.414 and now 1.941 / 3.413 at batch 16.

**6 pages** per ring are the best of those we tried at batch 16: 4, 6, 8 and 12 took 5862, 5762, 5808 and 5919 us.

### Hopper: 128 columns where every SM still has two Tasks

The last projection of Qwen3-1.7B has 151,936 columns, enough to give every SM several Tasks of any width.
So on an H100, a kernel gets tiles of 128 columns instead of 64 if every SM then still has at least two Tasks, and has half as many to start and to finish.
At batch 1 and 4 these general tiles also replace the ones for few rows there, because several Tasks of an SM overlap only with general tiles.

**Measured** on an H100, in microseconds per step:

| | Before | With 128 columns |
| --- | --- | --- |
| Qwen3-1.7B, batch 1, before: tiles for few rows | 1793 | 1788 |
| Qwen3-1.7B, batch 4, before: tiles for few rows | 2024 | 1987 |
| Qwen3-1.7B, batch 16, before: 64 columns | 2459 | 2403 |
| Llama 3.2 1B, batch 1, before: tiles for few rows | 1158 | 1164 |
| Llama 3.2 1B, batch 4, before: tiles for few rows | 1268 | 1260 |
| Llama 3.2 1B, batch 16, before: 64 columns | 1463 | 1448 |

On a B200 the tiles for few rows stay, because general ones with 128 columns were 3 to 13 us slower.

### Few rows: products with long columns keep the general tiles

A narrow tile over many steps computes for longer than it loads.
So a product with more than 256 steps per column keeps the general tiles, and so does one with more than 1024 elements of `x` per column.

**Measured** on Qwen3-1.7B on a B200. The number is the time of a step with general tiles, compared with tiles for few rows:

| Product | Batch 1 | Batch 4 | Batch 16 |
| --- | --- | --- | --- |
| Down projection | 26 us less | | |
| Output of attention | 27 us more | no change | 36 us less |
| Queries, keys and values | | | 22 us more |

The two limits lie between these few points, so another model may need others.
An H100 has the same limits. There, a step of Qwen3-1.7B with tiles for few rows in the down projection was 3 us slower at batch 1 and 16 us at batch 4, with one start and up to 16 pages.

## Inside an SM

### Warps have roles

One warp loads, one stores, and the others compute, so all three happen at the same time.
If the same threads did everything, the memory would wait for the arithmetic and the arithmetic for the memory.
Channels between the roles say which page is full and which is free.

**Derived.** This is common practice for such kernels, and we have no version without it.

### Four pages for an input, one for the result

Four pages hide the latency of a load while the tensor cores work on another page.
The storer writes one tile at a time, so a second page for it would only take SMEM from the inputs.

**Derived** for the result, **judgement** for the number four.

### One pool of SMEM for all families

Families run one after the other on an SM, so they use the same SMEM, and the pool is as large as the largest family needs.

**Derived.** It also means that two *different* families cannot overlap on an SM ([idea](../Improvements.md#overlap-two-kernels-on-an-sm)).

### Registers move once, at the start

On Hopper, the sum of a product lives in registers, so the consumers need many and the loader needs few.
For large batches the service warps keep 40 registers per thread and the consumers get 232.
This happens once, because consumers would otherwise wait for registers before every Task.
For small batches the service warps keep 168, since they also compute in attention, where they would spill with 40.
We learned this from a mistake. Smaller tiles need one warpgroup of consumers instead of two, and only consumers computed attention then.
So attention had half as many warps to load the cache with, and batch 16, which reads the most of it, gained the least.

On Blackwell the sum lives in tensor memory, so every thread gets all 256 and none have to move.

**Measured together** with one wait per Task and longer steps: batch 16 went from 3.642 to 2.920 ms on Qwen3-1.7B on an H100. Whether fewer than 168 would do was not recorded.

### The Tasks of a family overlap

The first page of a Task takes 1 to 2 us to arrive.
So the loader already loads for the next Task while the consumer finishes this one and the storer writes it.
It loads the weights first and what the epilogue needs last, because the current epilogue still uses that page.
Parts of a split Task don't overlap, since an SM rarely has two.

**Measured together** with the split search for the best token and the single signal per row: 2 to 12% less time on Qwen3-1.7B and Llama 3.2 1B on an H100.
In a recorded run, the last projection alone changed little: from 303 to 310 us at batch 1, and from 267 to 255 at batch 16.

### Kernels without a matrix product read HBM directly

A sum over the four experts of a row does little arithmetic, and no thread would have something else to do while the data is on its way.
So these Tasks have no roles and no pages. Every thread loads its own elements, four at a time, and stores the result.
Finding the top experts is similar: a warp keeps the 32 scores of a row in registers, and needs one reduction over its lanes per expert.

**Derived.** GPT-OSS 20B runs such Tasks on an H100 and a B200. They were not compared with Tasks that have roles.

### Hopper: start the next multiplication before the last one is confirmed

One multiplication stays in flight while the consumer waits for the next page.
Otherwise the tensor cores would be idle between two steps.

**Measured together.**

### Blackwell: two products at once, and pages freed by the hardware

Tensor memory has room for the results of two Tasks in most families, so one is multiplied while the other is read.
The hardware itself says when a page has been used, so no thread waits for that.

**Derived.**

### Load the weights before the input is ready

The weights of a product depend on no other Task.
So the loader fills its pages with them first, and only then waits for `x`.
The latency of the first weights is then hidden behind the wait.
It is allowed only if no Task writes the weights, and the generator checks that.

Tasks for few rows always do this.
Tasks with general tiles do it if they compute a single product.
With two, as in the gate and up projections at batch 16, it made a step slower on an H100, probably because twice as many loads compete with the end of the kernel before.

**Measured**, in microseconds per step. On an H100 at batch 16, with 128 columns in the last projection:

| Loaded early | Qwen3-1.7B | Llama 3.2 1B |
| --- | --- | --- |
| Nothing | 2403 | 1448 |
| Only gate and up | 2410 | 1488 |
| All except gate, up and the last projection | 2357 | 1420 |
| Everything | 2369 | 1462 |

For the last projection alone it makes no difference (2355 us either way).
With tiles for few rows and at most 6 pages:

| | Early | After the wait |
| --- | --- | --- |
| H100, Qwen3-1.7B, batch 1 and 4 | 1698, 1860 | 1739, 1907 |
| H100, Llama 3.2 1B, batch 1 and 4 | 1126, 1215 | 1130, 1216 |
| B200, Qwen3-1.7B, batch 1, 4 and 16 | 1251, 1351, 1487 | 1277, 1366, 1532 |
| B200, Llama 3.2 1B, batch 1, 4 and 16 | 794, 839, 921 | 801, 847, 940 |

On the H100, the products with general tiles load early in both columns. On the B200, none does in the right one.
With up to 16 pages, early loads cost 29 and 15 us on a B200 at batch 1 and 4 instead, so the two choices belong together.

### L2 drops weights first

A step reads each weight once, and by the next step it has long left L2.
Until then it only takes space from results that other SMs are about to read.
So every load of a right operand that no Task writes tells L2 to drop these bytes before others (`evict_first`, an option of the copy instruction).
Several SMs may still read the same tile at nearly the same time. That was no problem in what we measured, not even for experts at batch 16, where rows pick the same expert.

**Measured** on 29 December 2026 with real weights, in microseconds per step. On the H100 it is the median over two starts, and on the B200 one start:

| Batch | 1 | 4 | 16 |
| --- | --- | --- | --- |
| H100, GPT-OSS 20B, before | 2671 | 6233 | 13656 |
| H100, GPT-OSS 20B, dropped first | 2380 | 5840 | 13420 |
| H100, Qwen3-1.7B, before | 1664 | 1790 | 1971 |
| H100, Qwen3-1.7B, dropped first | 1634 | 1745 | 1996 |
| B200, GPT-OSS 20B, before | 2532 | 4778 | 12515 |
| B200, GPT-OSS 20B, dropped first | 2107 | 4380 | 11972 |
| B200, Qwen3-1.7B, before | 1233 | 1298 | not timed |
| B200, Qwen3-1.7B, dropped first | 1188 | 1294 | 1361 |

Starts of the same Qwen3-1.7B kernels differed by up to 3% on that H100, so only GPT-OSS shows a clear gain there.
We don't know why it gains so much more. Its experts read weights of a different place in every step.

### Row sums are kept on Hopper and computed again on Blackwell

Several Tasks of an SM need the same sum over a row of `x`.
On Hopper the sum is alive in registers anyway, so keeping it is free.
On Blackwell it saves no time, because the consumers have nothing else to do during the product, and it made the megakernel of one test graph spill.

**Derived** for the time. The spill was seen in the assembled code.

## Attention over a cache

### Prepare the new token inside the attention Task

A model writes the norms of queries and keys, the rotation and the appends to the caches as separate operations.
The compiler fuses them into the attention Task, where the new query, key and value stay in registers.
As Tasks of their own they would add writes to HBM and waits for Events to every layer, and between kernels is where we [lose the most time](../Improvements.md#between-kernels).
If several Tasks share a long cache, each prepares the query again, and only one appends.
If the steps cannot be fused, compilation fails, so a slow version is never emitted by accident.

**Derived.** We have never run them as separate Tasks. Attention was a single operation in the graph before, and splitting it there did not change the kernels: of 234 emitted megakernels 120 are the same text, and the 114 of Llama differ in one argument that they do not use. For Llama 3.2 1B and 3B at batch 1 and 16, on both targets, the PTX is identical. So nothing was timed.

### Work on a window of tokens

A warp loads 8 tokens at once on Hopper and 16 on Blackwell.
The number comes from the share of the bandwidth that an SM has, times a latency of about 1 us: 25 KB on an H100 and 54 KB on a B200.
A window also saves arithmetic, because its sums share one shuffle tree and its softmax is rescaled once instead of once per token.
The first window is loaded before the Task waits for its input.

**Measured together.** Before, nearly all of the 58 us per layer at batch 16 on a B200 were arithmetic. More tokens on their way did not help with 8 per warp.

### The softmax uses powers of two

The GPU has an instruction for `2^x` but none for `e^x`, which costs a multiplication more.
So the scores are multiplied by `log2(e)` as part of their scale, once, and the softmax then takes powers of two.

**Derived.**

### Blackwell: stream long caches through SMEM

Registers limit how many tokens can be on their way.
If a Task may read more than 1024 tokens, they go through pages in SMEM instead.
This starts with a trip to memory, so it does not pay off for short caches.
The first pages are requested before the wait for the queries, which hides a part of that trip. That made no clear difference (1369 against 1373 us per step for Qwen3-1.7B at batch 16).

**Measured** on Qwen3-1.7B at batch 16 on a B200, in microseconds per step:

| Tokens in the cache | 300 | 1088 | 2176 | 3500 |
| --- | --- | --- | --- | --- |
| Registers | 1498 | 1805 | 2225 | 2792 |
| Pages in SMEM | 1511 | 1696 | 1942 | 2298 |

### Many query heads per KV head: multiply a window in parts

A thread holds one product for every pair of a query head and a token of its window.
Models with 2 to 4 query heads per KV head fit with the full window. With 8, as in GPT-OSS, the megakernel spilled on both GPUs, up to 224 bytes per thread, inside the loop over the cached tokens.
A spilled register costs a trip to memory each time it is used.
(On Hopper, [long caches](#hopper-long-caches-with-8-query-heads-per-kv-head-go-to-the-tensor-cores) now take another kernel.)

So the window stays as it is, 8 tokens on Hopper and 16 on Blackwell, but with 8 heads a warp multiplies 4 of its tokens at once:

- The keys of a part make room for those of the next window as soon as they are multiplied, so just as many loads are on their way.
- The sums of two parts are combined as soon as both are there. That takes as many shuffles as to sum the whole window at once.
- In the softmax, each value is replaced by the next one right after its use. Otherwise the compiler moved the additions behind all the loads, and kept 64 or 128 weights in registers until then.

An earlier version took a window of 4 on Hopper instead. That halved the loads on their way, and on Blackwell some registers were still spilled.

**Derived** from the assembled code of two attention layers of GPT-OSS's size, at batch 1, 4 and 16. Nothing spills there, and the megakernel for Blackwell takes 190 registers instead of all 255. With all 24 layers, 40 and 56 bytes spill on Hopper at batch 4 and 16. They are counters of the loop over the layers, which the assembled code reads once per round of two layers and never in an inner loop. These kernels run on both GPUs since then, but were not timed against the ones that spill. With 8 tokens at once both still spill.

### Hopper: long caches with 8 query heads per KV head go to the tensor cores

Every cached token has to be multiplied by each query head that shares its KV head.
So the arithmetic per byte grows with that number, and with 8 it is the limit: an SM of an H100 needed about 60 ns per token of GPT-OSS 20B at batch 16, and its share of the memory brings one in 10.

Attention to cached tokens is two matrix products with a softmax in between, and so tensor cores can do most of it:

- **A page has 128 tokens**, and each of the two warpgroups takes 64, which are the rows of a WGMMA. The first product gives the scores, `keys @ queries`. The second gives the weighted sums, `valuesᵀ @ weights`. TMA brings keys and values as both products read them, so threads write only the queries and the weights.
- **A thread keeps the same heads in both products.** So the peak and the sum of a head never move between threads. All warps exchange only the largest score of each head, once per page.
- **No weight is rounded.** Tensor cores take 16 bits and a weight of the softmax has 32. It is cut into three numbers of `bf16` that add up to it exactly, and all three are multiplied. That takes 24 columns instead of 8, which is still little work for tensor cores.
- **Split-KV stays as it is.** Each warpgroup leaves a softmax like a warp did before, and they are merged in the same way.

The rule follows from the shape, not from a model: `bf16` caches, heads of 64 elements (the 128 bytes that a swizzle permutes), 8 or 16 query heads per KV head (WGMMA computes at least 8 columns), and room for at least 512 tokens per Task. All other attention keeps its kernels: with 1 to 4 query heads per KV head, as in Qwen3 and Llama 3.2, the PTX of our test graphs is identical for both GPUs. For GPT-OSS 20B with 4096 positions, the full-attention layers change at batch 4, 8 and 16, and those with a window and batch 1 do not.

**Derived.** The 60 ns come from recorded steps on an H100 (29 December 2026), and the 10 ns from the bandwidth. The kernel compiles for batch 1 to 16 without spilling, and gives the tokens of HuggingFace. It was only measured [together](#hopper-rows-with-the-same-expert-are-computed-together) with the grouped experts. Neither the 512 tokens nor the 4 pages of the ring are tuned.

### A sliding window needs few parts

A query that attends to 128 tokens at most is not divided among 16 SMs.
There are only as many parts as it takes to load all tokens at once, 64 on Hopper and 128 on Blackwell. That makes 2 parts on Hopper and a whole Task on Blackwell.
Further parts would start no load earlier, and the merge would have more to read.

**Derived.** Not compared with more parts.

## Between steps

### Start the next step before the host has the last token

The host queues a step whose input is still on the GPU, and only then reads the token of the step before.
So the GPU does not wait for the host.
If a sequence ends, the step that was already started is wasted.

**Measured** with the same kernels: about 12 us less per step on an H100 and 12 to 15 us on a B200, for both models at every batch size.
A slower host would make the wait longer.

## What we decided against

| Alternative | Why not |
| --- | --- |
| Add partial results to the output atomically | The order of the additions, and so the rounding, would change from run to run. |
| Decide at run time which page holds what | It needs lookups on the fast path, and the compiler knows the answer. |
| Tiles or fusions for one model or one shape | They break with the next model. A rule must follow from sizes and structure. |
| Tiles of 48 columns for the gate and up projections at batch 16 on an H100 | Tensor cores need at least 64, and plain arithmetic for 16 rows took 5.65 ms per step instead of 2.46. Those kernels also spilled registers. |
| At most 2 parts for a split product | Measured on an H100: 133 us slower for Qwen3-1.7B at batch 16. |
| General tiles for queries, keys and values at batch 16 on a B200 | Measured: 22 us slower. |
| The tensor cores of Hopper for 4-bit weights, with one row per Task | Threads decoded the weights to `bf16` in their registers, and WGMMA multiplied. Measured for GPT-OSS 20B on an H100, against threads that also multiply, with the same tiles: 1% slower at batch 1 (2.39 against 2.38 ms), 3% slower at batch 4 (4.64 against 4.52) and 2% faster at batch 16 (13.19 against 13.45). Decoding is most of the work, and it stays with the threads. With several rows it [looks different](#hopper-rows-with-the-same-expert-are-computed-together). |
| Dividing the pages of shared experts evenly among SMs, instead of whole tiles | Measured without the merge that it needs, so with wrong results: 3 to 4% faster at most for GPT-OSS 20B at batch 16 on an H100. The merge would take part of that. |
| Loads of shared experts issued by a warp that also multiplies, or 2 and 3 pages per load | Measured on an H100: neither was faster. |
| All threads of a warpgroup add up the squares of a norm, if a page has at most 16 rows | Measured for GPT-OSS 20B at batch 16 on an H100: 5649 against 5659 us, which is no difference. Now a quarter of the threads do it. |
| A pause of 8 ns between looks at an Event | Measured: no gain on a B200. |
| Choosing the SM of a merge | See [above](#merges-get-no-special-place). |
| A faster conversion from `bf16` | We use a shift and a mask now. It made no measurable difference. |
