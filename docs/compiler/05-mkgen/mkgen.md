# mkgen

`mkgen` is the last step of the compiler.
It takes a verified task graph and writes the source code of one GPU program, the **megakernel**, in Mojo.
It is the only part of Obelisk that knows a specific GPU, which today is NVIDIA Hopper (H100, H200) or Blackwell for data centers (B200).
The text describes Hopper first. [Section 6](#6-blackwell) says what is different on Blackwell.

The chapter assumes the hardware terms of [GPUArchitecture](../../preliminaries/GPUArchitecture.md) and the task graph of [mkt](../04-mkt/mkt.md).

## What is left to decide

By the time a graph reaches `mkgen`, it is known which Tasks exist, what each one loads and stores, which Events order them, and how the work inside a Task is divided among roles.
Five questions remain, and all of them depend on the GPU:

1. Which SM runs which Task?
2. What if there are fewer Tasks than SMs?
3. How do the roles of all Tasks fit into one CTA, whose shape cannot change after the launch?
4. Which instructions implement channels, tokens and Events?
5. How does a program with hundreds of tensors find them all?

## Why emit source?

One could generate machine code, or an IR one step above it.
We emit Mojo source instead, for three reasons.

- **The last mile is already solved.** Register allocation, instruction selection and scheduling within a warp are done well by the compiler below us. What it cannot do is decide what runs on which SM. We do that part and leave the rest.
- **The result can be read.** When a kernel is wrong or slow, a person can open it, see the loop over the stream steps, and change a line to test an idea.
- **Tests run without a GPU.** The elementwise math of a kernel is an ordinary function, which also runs on the CPU. The kernel itself can be compiled for an H100 on a laptop, and the PTX inspected.

The price is a loss of control: we ask for a register budget, but the compiler below decides how many registers the code needs.
So a budget is a request until the final binary has been inspected.
The tests inspect PTX, the assembly language *before* registers are assigned, which catches values that were placed in memory on purpose but not a spill by the last compiler.
The last compiler is the assembler, `ptxas`. It also runs without a GPU, and the tests ask it where it is installed ([Register Spilling](../../preliminaries/RegisterSpilling.md)).
What really runs is assembled by the GPU's driver. On a machine with the GPU, `Model.kernels()` reports the registers and the spilled bytes of each kernel, and the GPU tests fail if anything was spilled.

Only code that depends on the graph is emitted.
Everything else, such as how to signal an Event or how to run attention over a cache, is a library that the emitted source imports.

## 1. Mapping Tasks to SMs

The compiler could compute a list of Tasks for each SM, or let the SMs fetch Tasks from a queue at run time.
A list needs concrete shapes and must be read from memory.
A queue needs an atomic operation per Task, and its order cannot be checked in advance.

Obelisk uses a rule instead.
One CTA is launched per SM.
The Task families run in program order, and within a family SM `s` of `S` runs the Tasks

```text
s,  s + S,  s + 2S,  ...
```

The rule is two integer operations, it works for any batch size, and it needs no memory.

```text
        SM 0       SM 1       SM 2       SM 3
k0    [0] [4]    [1] [5]    [2] [6]    [3] [7]
k1    [0] [4]    [1] [5]    [2] [6]    [3] [7]     each starts when its Events allow
```

There is no barrier between `k0` and `k1`.
An SM that has finished its share of `k0` goes on to `k1`, and stops only when an Event that it needs has not fired.

**Why this cannot deadlock.**
All SMs go through the families in the same order, and a family only waits for earlier ones.
Look at the earliest family that still has an unfinished Task.
Everything it waits for belongs to earlier families, which are done, so it can proceed.
The argument needs every SM's program to be running.
A CTA that is not resident never signals anything, so the launcher never starts more CTAs than the device has SMs.

### Which tile is Task `i`?

The rule above numbers the Tasks, but a grid has two dimensions.
Numbering it row by row would make SMs that run together share their row of `x`, but read up to 132 different columns of the weights.
Obelisk numbers the tiles in groups of 8 rows, and goes down the rows of a group before moving to the next column:

```text
         tj=0  tj=1  tj=2
ti=0      0     8    16
ti=1      1     9    17
...      ...   ...   ...
ti=7      7    15    23
```

Now eight SMs read the same weight tile at about the same time.
HBM delivers it once, and the L2 cache serves the other seven.
The size of the group can be tuned.

## 2. When there are too few Tasks

Generating text produces one token at a time, so `x` has one row per sequence.
Take a product of `x: [1, 6144]` with `w: [6144, 2048]`.
With tiles 64 columns wide, the grid is `1 x 32`: 32 Tasks for 132 SMs, and 100 SMs have nothing to do.
Each of the 32 walks through 48 stream steps while the rest look on.

Smaller tiles would create more Tasks, but 64 columns is already the narrowest tile that `mkgen` supports.
So we divide the other axis, the one that is summed.

### Split-K

A sum can be cut into parts that are added up at the end:

```text
sum over 48 steps  =  (steps 0..11) + (steps 12..23) + (steps 24..35) + (steps 36..47)
```

With a **Split-K** factor of 4, each output tile is computed by four SMs, each of which walks a quarter of the steps.
The work has two phases:

1. **Partial sums.** 128 SMs compute 32 x 4 partial tiles. Each writes its accumulators, still in `f32`, to a scratch buffer and signals a counter.
2. **Merge.** 32 SMs wait until all four parts of their tile are there, add them, apply the epilogue and store the result.

What does it cost?
The bytes of the weights stay the same: every element of `w` is still read once.
Added are the scratch buffer, `4 x 1 x 2048` numbers of 4 bytes, or 32 KB written and read next to 25 MB of weights, and one more synchronization.
In return, 128 SMs instead of 32 pull weights from memory.

Two details make the result trustworthy.

- **The parts are added in a fixed order.** The usual alternative is to let each SM add its part to the output atomically. This needs no scratch buffer, but the order then depends on who comes first. Floating-point addition is not associative, so the same input could give different outputs on two runs.
- **The epilogue runs after the merge.** `relu(a + b)` is not `relu(a) + relu(b)`, so a fused nonlinearity cannot be applied to a partial sum.

The compiler splits a product only if its Tasks do not fill the GPU, and seldom if it has [few rows](#products-with-few-rows).
The factor is the largest one, up to 8, for which the parts still fit on the SMs, the steps divide evenly, and each part keeps at least two steps.

### Split-KV

Attention has the same problem.
To produce a token, a query `q` is compared with the keys of all previous tokens, and the values are averaged with the resulting weights:

```text
out = sum over t of exp(q . k_t) v_t  /  sum over t of exp(q . k_t)
```

(A constant factor in the exponent is left out.)
Qwen3-1.7B has 8 key-value heads, and each is a Task, so one sequence gives 8 Tasks.
Each reads its own part of the cache, which grows with every token.

This too is a sum over an axis, the tokens, so it can be split.
But an exponential overflows easily, so nobody computes the formula as written.
Each SM keeps three things for its slice of the tokens:

- `peak`, the largest score so far,
- `total`, the sum of the weights relative to it, `exp(score - peak)`,
- `acc`, the sum of the values with these weights.

Two such states can be merged without knowing how they came about.
Take the larger peak, scale each side by `exp(its peak - larger peak)`, and add.
At the end, `out = acc / total`.
In the language of algebra, the state is a monoid, just as the partial sum of Split-K is.
That is all a split needs.

For one sequence, 8 Tasks are split 16 ways, which gives 128.
For 4 sequences there are 32 Tasks and the factor is 4.
For 16 sequences there are 128 Tasks already, and nothing is split.

### Split-Argmax

The last step of a decoder is to find the largest of about 150,000 scores per sequence.
For one sequence that is a single Task: one SM reads 300 KB while 131 wait.
The largest element of a row is the largest of the largest elements of its slices, so this can be split as well.
Each part stores its best score and the column of it, and the merge picks the winner.
If two scores are equal, the smaller column wins, in a part as in the merge, so the result does not depend on the split.

Two limits apply here, both settings of the target:

- **A part scans at least 2048 columns**, which is 4 KB. At its share of the HBM bandwidth, an SM reads that in about 0.2 us. The first bytes take longer than that to arrive, so smaller parts would hardly finish sooner.
- **A row has at most 64 parts**, because the work of the merge grows with their number.

Neither has been swept on a GPU.

### Where the merges run

Merge `i` runs on SM `i`, like any other Task.
It looks tempting to choose the SM instead, for example one that had no part to compute.
But a merge cannot start before the last part is stored, and whatever needs the result waits for the merge.
An SM that is free earlier only waits longer.
A choice would also have to know which Tasks come next, and would be right for one graph and wrong for another.

### Where the splits belong

A split changes which Tasks there are, not the instructions, so it is a pass on the task graph: `split_reductions` in `mkt`.
`mkgen` calls it with the number of SMs before it verifies the graph.
The scratch buffers and the counters between the two phases are therefore ordinary buffers and Events, and the verifier proves that no merge reads a part too early.
All splits require a batch size that is known at compile time.

## 3. One CTA for the whole program

The threads of a CTA are fixed when the program is launched, and the program contains every Task family.
So all families must live in the same CTA, with the same number of threads and the same SMEM.

A CTA has one **service warpgroup** and one or two **consumer warpgroups**:

```text
warp 0        loader    asks the TMA for tiles, waits for Events
warp 1        storer    asks the TMA to store results, signals Events
warp 2, 3     idle in a matrix product
warps 4..     consumer  drives the tensor cores, computes the epilogue
```

Why spend a whole warpgroup on two warps?
Registers can only be moved between whole warpgroups.

### Moving registers

The loader needs a handful of registers, for coordinates and addresses.
The consumer needs as many as it can get, because the accumulator lives in them.
But a launch gives every thread the same number.
With 384 threads and 65,536 registers, that is at most 168 each (170, rounded down to a multiple of 8).

So the first thing the program does is to move registers.
The service warpgroup gives back all but 40 per thread, and the consumers grow to 232:

```text
at launch      128 x 168  +  256 x 168  =  64,512
afterwards     128 x  40  +  256 x 232  =  64,512
```

The kernel has to declare the number at launch (`.maxnreg` in PTX).
Without the declaration, the assembler ignores the instructions that move registers and picks one number for all threads.

This happens once, not once per Task, since the consumers would otherwise have to wait for registers again and again.

For decoding with small batches the numbers are different: one consumer warpgroup with 232 registers, and a service warpgroup that keeps 168.
In attention and the final search for the best token the service warps should help with the arithmetic.
With only 40 registers they would spill.

On Hopper, a megakernel whose Tasks [share picked matrices](#rows-that-pick-the-same-matrix) has a third warpgroup, the **loader warpgroup**, which only loads tiles in those Tasks and is idle in all others.
Then all three warpgroups keep the 168 registers of the launch.

### Attention over a cache

At batch 16, an attention Task of Qwen3 reads far more cached tokens than registers can hold, and it has two enemies: the latency of HBM and the arithmetic per token.
So a warp works on a *window* of tokens, 8 on Hopper and 16 on Blackwell (`loads_in_flight`), or fewer if many query heads share the keys and their products would not fit in registers.

```text
load the keys and values of the first window
wait for the Events                       <- only the query, key and value of the new token need them
loop:
    multiply the query with all keys      each lane has a few elements of each vector
    load the next keys                    into the registers that are now free
    sum over the lanes                    one shuffle tree gives lane l the score of token l % window
    softmax weights                       one maximum and one rescaling per window, not per token
    add the weighted values
    load the next values
```

Two things are gained.
Loads are on their way during most of the arithmetic, and the first ones even while the Task waits for its input.
And a window needs about as many shuffles as it has tokens, plus a few, where one sum per token would need five shuffles each.

Loading before the wait is allowed because no other Task of the graph writes the caches or the positions.
The generator checks that (`check.rs`) and refuses a graph where it does not hold.

Registers still limit how much is on its way at once.
So where a Task may have to read more than 1024 tokens, Blackwell streams them with TMA through a ring of pages in SMEM (`_CacheRing`), and loads the next pages during the arithmetic.
The ring starts with a trip to memory, so a short slice does better without it.
A step of Qwen3-1.7B with 16 sequences on a B200, in microseconds:

| tokens in the cache | registers | ring |
|---|---|---|
| 300 | 1498 | 1511 |
| 1088 | 1805 | 1696 |
| 2176 | 2225 | 1942 |
| 3500 | 2792 | 2298 |

From 1088 tokens on, the ring reads the cache at the bandwidth of the memory.

With 8 query heads per KV head, arithmetic takes several times as long as loading, and a ring alone would not help.
Hopper then gives the pages to the tensor cores (`CacheProducts` in the runtime):

```text
write the queries to SMEM
loop over pages of 128 tokens:            warpgroup w has tokens 64 w .. 64 w + 63
    scores = keys @ queries               WGMMA, 8 columns
    peak   = largest score of each head   shuffles in a warp, then SMEM and a barrier for all 8 warps
    write the softmax weights to SMEM     each as three numbers of bf16 that add up to it
    sums   = sums · decay + valuesᵀ @ weights      WGMMA, 24 columns
```

A thread holds the same heads in the scores and in the sums, which is why it can rescale its sums alone.
Tokens behind the end get the weight zero, and their values are cleared in SMEM, because a cache may hold numbers there that are not finite.
[Choices](../../performance/Choices.md#hopper-long-caches-with-8-query-heads-per-kv-head-go-to-the-tensor-cores) says when this kernel is used, and why.

### Keeping values out of registers

The budget is shared by everything that is alive at the same time, and in a megakernel that is more than one kernel's values.
All layers run in one loop.
What a family computes from the number of its SM or thread is the same in every round, so the compiler below us computes it once, before the loop.
For a single value that is a good idea.
For all families together it occupied up to 74 registers for the whole run, counted in the PTX, and Llama-3.2-3B and Qwen3-8B spilled at batch size 1, although none of their kernels spills when compiled alone.

So each family reads these numbers from the hardware again, in a way that the compiler may not move.
That costs a few cycles per family, next to about a microsecond for one load from HBM.
At most 51 registers now stay occupied, and none of the graphs we compile spills.

The same reasoning decides what a consumer may keep between two Tasks.
Registers are scarcest in the stream loop, where the accumulators are.
A value that is alive there anyway, such as the sum over a row that the next Task needs too, can be kept through the epilogue without raising the peak.

### SMEM as a pool

Task families do not run at the same time on one SM, so they can use the same SMEM one after the other.
The program reserves one pool, as large as the largest family needs, and every family lays out its own slots in it.
In the two-layer example of [Pipeline](../Pipeline.md):

```text
0 KB             64 KB            128 KB       160 KB
│ x   4 x 16 KB  │ w   4 x 16 KB  │ out 1 x 32 │
```

### Overlapping the Tasks of a family

A pipeline that stops after every Task pays for it: the first page of the next one takes 1 to 2 microseconds to arrive, and the tensor cores wait.
So within a family of whole matrix products, each role has its own loop over the Tasks of the SM.
The loader already fills slots for the next tile while the consumer finishes this one and the storer writes it back.
Nothing new is needed to make this safe: the channels between the roles already say which slot is free and which is full.

It decides the order in which the loader works, though.
A tile that the epilogue reads, such as a residual, has a single slot, and the epilogue of the current Task still uses it.
A loader that waited for that slot first would leave the slots for the weights empty.
So it loads the weights first and this tile last.
More slots for it would only take SMEM from the weights: the consumer needs the tile after all stream steps, which leaves enough time for it to arrive.

Storing overlaps too.
If all Tasks of a row signal the same Event, an SM signals once for all of its Tasks in that row, which saves fences and atomic operations.
Parts and merges of a split Task do not overlap, because an SM rarely has two of them.

## 4. From abstract operations to instructions

| In the task graph                   | On Hopper                                                         |
| ----------------------------------- | ----------------------------------------------------------------- |
| channel with `D` slots              | `D` pieces of SMEM, each with a "full" and an "empty" mbarrier    |
| take a free slot                    | wait on "empty"                                                   |
| start a load, hand the slot on      | tell "full" how many bytes to expect, start the TMA copy          |
| take a filled slot                  | wait on "full"                                                    |
| start a multiplication, wait for it | WGMMA, commit, wait                                               |
| give the slot back                  | every consumer thread arrives on "empty"                          |
| store a tile, wait for it           | TMA store, commit, wait until the *writes* are done, proxy fence  |
| signal an Event                     | atomic add with release semantics                                 |
| wait for an Event                   | load with acquire semantics, repeated until the count is reached  |

The structure of a Task's code follows its roles one to one, so the emitted source can be compared with the IR by eye.

### Events

An Event family is an array of counters, and a Task computes the index of its counter from its coordinates.
There is no table to look up.

Three small measures keep the waiting cheap:

- **Skip repeated waits.** If a producer's tile covers two stream steps, only the first of them waits. If an SM runs several Tasks of the same row, only the first Task waits, since an Event that has fired stays fired.
- **Back off.** A loader that finds its Event not ready sleeps for a moment before it looks again. Otherwise 131 idle SMs would flood the L2 with reads while one of them does the work that they are waiting for.
- **Separate cache lines.** Each family's counters start on a cache line of their own.

All counters are set to zero before each launch.

## 5. Finding hundreds of tensors

A decode step of Qwen3-1.7B has 143 Task families, 259 buffers that the caller provides, and 198 Event families.
Its TMA copies need 283 descriptors of 128 bytes.
That is more than the parameters of a kernel can hold.

So the host writes two tables into GPU memory once, before the first run: one with descriptors, and one with the addresses of buffers and Events.
The entries are in the order in which the program uses them.
Each Task family takes the next few entries, and a cursor moves on.

This has a second benefit.
The layers of a model are identical apart from their tensors.
Once the tensors come from a table, the code of two layers is identical too, so it is emitted once and called in a loop:

```mojo
k0_tasks(...)                 # embedding
k1_tasks(...)                 # queries, keys, values of the first layer
k2_tasks(...)                 # attention
k3_tasks(...)                 # output projection of the first layer
for _ in range(27):
    k4_tasks(...)             # gate and up projections
    k5_tasks(...)             # down projection
    k6_tasks(...)             # queries, keys, values of the next layer
    k2_tasks(...)             # attention
    k8_tasks(...)             # output projection
...
```

The first layer has functions of its own where it reads the embedding, which is cut into other Tasks than the result of a layer.
In total, the 143 families share 11 functions.
The size of the program does not grow with the depth of the model.

## 6. Blackwell

The task graph for a B200 looks the same as for an H100, apart from sizes: which Tasks there are, what they load and which Events order them.
Mapping, splits, tables and Events work as described above, with 148 SMs instead of 132.
What changes is how a matrix product is computed.

### Tensor memory

On Hopper, 128 threads issue a multiplication together, and the sum stays in their registers.
On Blackwell, **one thread** issues it for the whole CTA, and the sum stays in **tensor memory**.
This is a memory of its own on each SM, with 128 rows of 512 numbers.
Ordinary instructions cannot compute on it, so the result is copied to registers first.

```text
Hopper      pages ──► tensor cores ◄──► registers of 128 or 256 threads ──► epilogue
Blackwell   pages ──► tensor cores ◄──► tensor memory ──► registers, 32 columns at a time ──► epilogue
```

Two things follow.

- **Registers are no longer scarce.** A thread needs them only for the columns that it is working on. So 256 threads are enough, each can have the maximum of 256 registers, and none have to be moved.
- **The roles divide differently.** The consumer has nothing to do with the multiplication, so a third service warp issues it:

```text
warp 0        loader    asks the TMA for tiles, waits for Events
warp 1        storer    asks the TMA to store results, signals Events
warp 2        products  waits for pages, issues the multiplications
warp 3        idle in a matrix product
warps 4..7    consumer  sums rows meanwhile, then reads the products and computes the epilogue
```

Four consumer warps are not a choice: each warp can only read a quarter of the rows of tensor memory.

### Who says that a page is free?

On Hopper the threads wait until their multiplication is done, and then say that its pages are free.
On Blackwell nobody has to wait.
The issuing thread asks the hardware to arrive at an mbarrier when everything issued so far is done:

```text
for each stream step:
    wait on "full" of the pages
    issue the products
    when they are done, arrive on "empty" of the pages      (tcgen05.commit)
when all are done, arrive on "products ready"               (tcgen05.commit)
```

The consumer waits for "products ready" before it reads tensor memory.
If it also sums the rows of a page, "empty" expects its threads in addition to the hardware.

There is a trap.
The mbarriers are set up again for each Task family, and nothing promises that arrivals come in the order in which they were asked for.
The results could be ready while the arrival for some page is still on its way.
It would then count for a page of the next family.
So the loader waits after its last Task until every page is empty.
It has nothing else to do at that point.

There is a second one, on both GPUs.
A thread sets up an mbarrier with ordinary writes, but TMA completes it along another path of the hardware, the *async proxy*.
Without a fence between the two, TMA may still see the old mbarrier, and whoever waits for the new one waits forever.
`fence_new_mbarriers` is that fence, and every family calls it after setting up its mbarriers. A missing one may not show in a run, so the audit of the PTX looks for it.
Before it existed, attention with pages that were requested right after the setup hung on a B200.

### Two Tasks at once

The epilogue reads a product from tensor memory, and the next product must not overwrite it meanwhile.
But there is room for two in most Tasks, so tensor memory is divided into two **slots**, and Tasks take turns:

```text
products   | Task 0 in slot 0 | Task 1 in slot 1 | Task 2 in slot 0 |
consumer                      | epilogue 0       | epilogue 1       |
```

A slot works like a page.
It has one mbarrier for "products ready" and one for "products read", on which the issuing thread waits before it starts the next product there.
If two Tasks do not fit, there is one slot, and the products of a Task wait for the epilogue of the one before.

### Weights before the wait

A product with more rows waits for `x` too, and its weights could be on their way meanwhile.
So the loader of a Task that waits once first fills all its pages of `w`, then waits, and then loads `x` along with the rest of `w` (`early_weight_loads`).
It does so on both GPUs, but only if no Task writes `w`, and only for a Task with a single product: with two, it made a step slower on an H100.

### Tiles

For large batches a tile has 128 rows, the most that one multiplication computes.
For small batches it has 64, since more would only be padding.
One multiplication of 64 rows keeps the tensor cores half busy, but a decode step waits for memory and not for them.

Two products that share their left side need twice the columns, and there are 512.
`mkgen` refuses a Task that needs more.

### Products with few rows

With one row, 63 of the 64 rows that a tensor core computes are padding.
That alone would not matter, because arithmetic is not the limit.
The harm is in the columns: a tile cannot be narrower than 64, so there are too few Tasks, and Split-K has to add partial sums through HBM and an extra round of waiting.

So a product with few rows, at most 7 on Hopper and 16 on Blackwell, gets Tasks that are as wide as it takes for every SM to have one, for example 48 columns for a result with 6144.
On Hopper, threads compute it in plain arithmetic, unless [rows read the same matrix](#rows-that-read-the-same-matrix).
On Blackwell, each Task computes in the cheaper of two ways, neither of which needs wide tiles:

- **Plain arithmetic.** The 128 consumer threads divide the columns and the steps of a page among them, and add up through SMEM. The time grows with every column and every row.
- **Swapped operands.** The tensor cores compute `wᵀ · xᵀ`, which is the transposed result. The columns of the tile are now the rows that a tensor core wants 64 or 128 of, and the few rows of `x` are the columns, of which 16 are enough. The time is the same for every tile of up to 128 columns and 16 rows.

A tile of 16 columns and one row is cheaper in plain arithmetic, and one of 48 columns on the tensor cores.
`swaps_few_rows` compares the two with numbers that were fitted to a B200.
Hopper's limit of 7 rows is where threads would become slower than the memory, by the same numbers.

```text
loader      fill the pages of w      wait for x       load all of x      the rest of w
consumer or tensor cores                                 multiply page by page  ─► result to SMEM
consumer                                                                barrier ─► epilogue, store
```

- **`x` stays.** A row of 2048 numbers is 4 KB, so all of it fits in SMEM next to the pages of `w`.
- **`w` comes early.** Weights depend on no other Task. The loader fills up to six pages before it waits for `x`, so the time of waiting is used for loading. The generator checks that no Task writes `w`, and refuses the graph otherwise.
- **Nothing is split**, so there is no merge to wait for.

The scheduler decides per product (`FewRowTiles`) and from its sizes whether it gets such tiles.
A tile can also be too narrow: the down-projection of Qwen3-1.7B would get 16 columns for 6144 steps, and then the arithmetic takes longer than reading the weights.
Such a product keeps the general tiles, which are wider because they divide the steps among several Tasks and merge the results.
On a B200 that made a step of the model 26 us shorter at batch 1, of about 1300.

On Hopper, a product with so many columns that every SM gets at least two Tasks of 128 columns keeps the general tiles too, with that width (`ManyColumnTiles`).
That is the last projection.

### A matrix of its own for every row

In a mixture of experts, each row is multiplied by the weights of the experts that the router picked for it.
All experts' weights are one tensor `[E, K, N]`, which the TMA sees as a matrix with `E * K` rows. A Task reads its expert `e` from HBM, and starts loading at row `e * K` instead of 0.
A result `[B, S, N]`, for `S` experts per row, is a matrix of `B * S` rows with one Task row each, so these are products with few rows as above.

Only the router's Event has to be there before the weights can come. The Event of the left operand is waited for after the first pages are on their way.

If `K` is not a multiple of the step, the last page reaches into the weights of the next expert. The TMA fills the missing columns of the left operand with zeros, so those rows do not count.

### Weights of 4 bits

A weight of type `mxfp4` has 4 bits, and 32 of them along `K` share a scale of one byte.
From here on such a tensor is a matrix of 32-bit words, so buffers, descriptors and pages need nothing new.
128 steps of `K` take 17 rows of words, and that is always the step of the stream:

```text
rows 0..16    one word per column: the codes of 8 consecutive steps
row  16       one word per column: the scales of steps 0..32, 32..64, 64..96 and 96..128
```

Only the code that multiplies knows what is in the words. The four bits of a code are not side by side in a word: they lie such that one rotation and one mask, or two for a quarter of the codes, turn it into an `f32`, or two codes at once into two numbers of `bf16`. For `f32`, the scale is applied to the sum of 32 products.
`extract/mxfp4.rs` describes the format, `obelisk/mxfp4.py` packs a checkpoint into it, and `runtime/nvidia/mxfp4.mojo` decodes it.

### Rows that read the same matrix

When many rows pick a matrix, several pick the same one. On Hopper, the Tasks of a family with 4-bit weights are then not divided among the SMs one by one (`emit/gemm/shared_rhs.rs`).
Each SM reads all picks, which are there before the first Task can start, and sorts the rows into **row groups** of up to 8 with the same matrix (`runtime/nvidia/row_groups.mojo`).
A **group tile** is one tile of columns for one row group, so it stands for up to 8 Tasks. The SMs divide the group tiles evenly:

```text
picks          row 0: 9    row 1: 4    row 2: 9
row groups     {0, 2} read 9      {1} reads 4
group tiles    ({0, 2}, columns 0..96)  ({0, 2}, columns 96..192)  ...  ({1}, columns 0..96)  ...
SMs            └──────── SM 0 ────────┘ └──────── SM 1 ────────┘
```

It is safe because the proof about the Tasks never said which SM runs which. A group tile waits for everything that its Tasks wait for, and then signals for each of them.

The threads of the service warpgroup and of the consumer warpgroup decode the weights to `bf16`, and WGMMA multiplies `wᵀ · xᵀ` with `wᵀ` from their registers.
WGMMA says which thread holds which 16 of the steps. So that a thread can use all 8 codes of a word that it loads, `x` lies in SMEM with its steps in the order in which the threads decode them.
A product has 64 rows, which a tile of 96 columns does not fill. It is computed in two *shares*, each with half of the steps and its own columns of `x`: 192 rows, for three instructions. The epilogue adds the shares up.

Each of the two has a ring of pages, which a warp of the loader warpgroup fills. It refills a page only after all four warps that multiply said that they no longer read it. A WGMMA that is complete for one warp may still read for another.

### A left operand that is changed first

The gains of a norm are usually part of the weights by now, but 4-bit weights cannot take them.
Then the Task has to multiply `gain * x` by the weights.
When `x` is in SMEM, the threads first add up its squares for the norm, then replace each element by its product with the gain, wait for each other, and start with the weights.

## Tasks without a matrix product

The results of a row's experts still have to be added up. Such a Task has no use for tensor cores or pages: each thread loads elements straight from HBM, does the arithmetic and stores the result.
The same template covers a kernel of nothing but elementwise math.

## Checks before anything is emitted

`mkgen` refuses to emit a program that the hardware cannot run as planned:

- the slots of all channels and their mbarriers fit into 227 KB,
- the CTA has at most 1024 threads and 65,536 registers,
- on Hopper, register budgets are multiples of 8 between 24 and 256, and the consumers' is not the smaller one,
- tiles have a shape that the tensor cores and the TMA accept,
- the accumulators fit: into the register budget of a thread on Hopper, into tensor memory on Blackwell.

A failed check is an error that names the Task family.
The alternative would be a kernel that spills, hangs or does not start.

## The same work as separate kernels

`mkgen` can also emit every Task family as a kernel of its own, launched one after the other.
The tiles, the instructions and the schedule are the same.
What differs is that a kernel starts only when the previous one has finished on all SMs, and that no Events are needed between them.

This is the baseline for the question whether a megakernel is worth the trouble.
The difference between the two is the gain from running everything in one program, and nothing else.
[Benchmarking](../../benchmarking/Benchmarking.md) explains how it is measured.

## Recording when each Task runs

The time of a whole step says that something is slow, but not what.
So `mkgen` can emit a megakernel in which every Task notes when it started, when its input was ready, when its first and last page arrived, when its result was computed and stored, and when it ended.
Each SM writes these times to its own part of a buffer in HBM, so SMs need not coordinate.
Without this option, the emitted program contains no trace of it.

The difficulty is the clock.
An SM has a counter that advances with every cycle and is cheap to read, but each SM's counter starts at another value.
The GPU also has a timer that all SMs share, but it advances in steps, and how large they are depends on the GPU.
We use both.
Tasks read the counter of their SM.
At the start and at the end of the megakernel, each SM waits for the shared timer to advance and reads its counter at that moment.
Every Task also reads both when it starts, but does not wait, so its reading of the timer is up to one step old.
Between two such points, a line converts cycles to shared time:

```text
shared time = t0 + (cycles - c0) * (t1 - t0) / (c1 - c0)
```

One line for a whole run was not enough, because the clock rate of an SM changes during a decode step.
The timer advances by 32 ns on an H100 and on a B200.
There is a check: a merge cannot start before its parts are done, so if it seems to, the conversion is off by at least that much.

Recording takes time as well: 2.5 to 6.6% of a step of Qwen3-1.7B on an H100, and 2 to 5% of one of GPT-OSS 20B.
A recorded megakernel shows where time goes, and the ordinary one shows how much there is.
[Benchmarking](../../benchmarking/Benchmarking.md) explains how to read the result.

## What is planned

[Improvements](../../Improvements.md#performance) has the whole list. Two entries concern `mkgen` most:

- **More of Blackwell.** Pairs of SMs can cooperate on one tile. `mkgen` does not do that yet.
- **Buffer reuse.** The emitted program allocates every intermediate tensor separately. Sharing them needs release Events, which `mkt` will insert.
