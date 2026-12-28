# GPU Architecture

This chapter describes the parts of an NVIDIA GPU that Obelisk makes decisions about, and nothing more.
The numbers are for the H100 SXM (the Hopper architecture), the GPU that Obelisk has been measured on.
Obelisk also generates code for Blackwell (B200). [mkgen](../compiler/05-mkgen/mkgen.md) explains what is different there.
Data hazards and buffer semantics are covered in [Preliminaries](./Preliminaries.md), and signals between SMs in [Runtimes](../runtime/Runtimes.md).

## The problem: arithmetic is cheap, moving data is not

Let's start with one matrix multiplication, `y = x @ w`, where `x` has one row of 2048 elements and `w` is a `[2048, 6144]` matrix in `bf16`.

- **Data:** `w` has 12.6 million elements of 2 bytes, so 25 MB must travel from the GPU's main memory to its processors.
- **Arithmetic:** each element of `w` takes part in one multiplication and one addition, so there are 25 million floating-point operations (FLOPs).

The H100 reads its main memory at 3.35 TB/s, so the data takes 7.5 µs.
It performs about 990 trillion `bf16` operations per second, so the arithmetic takes 0.025 µs.
The processors are idle for 99.7% of the time.

The ratio of FLOPs to bytes loaded is the **arithmetic intensity** of a program.
Here it is 1 FLOP per byte.
The ratio that the hardware can sustain is its **machine balance**: 990 T / 3.35 T, or about 295 FLOPs per byte.
A program below the balance is **memory-bound**: only less traffic, or better use of the memory's bandwidth, can make it faster.
A program above it is **compute-bound**.

Almost every decision in Obelisk is about one of two things: moving fewer bytes, or keeping the memory busy while something else happens.

## The SM

A GPU is a collection of independent processors, the **streaming multiprocessors (SMs)**.
An H100 SXM has 132 of them.
All SMs share the main memory, and each one also has memory of its own.

```text
┌────────────── SM 0 ──────────────┐   ┌─── SM 1 ───┐       ┌── SM 131 ──┐
│ registers     256 KB             │   │            │       │            │
│ tensor cores, FP32 units, TMA    │   │    ...     │  ...  │    ...     │
│ SMEM          up to 227 KB       │   │            │       │            │
└────────────────┬─────────────────┘   └─────┬──────┘       └─────┬──────┘
                 └───────────────────────────┼────────────────────┘
                                 ┌───────────┴───────────┐
                                 │ L2 cache      50 MB   │
                                 └───────────┬───────────┘
                                 ┌───────────┴───────────┐
                                 │ HBM   80 GB, 3.35 TB/s│
                                 └───────────────────────┘
```

It helps to divide the totals by 132, because a Task runs on one SM.
The fair share of one SM is about 25 bytes and 7500 FLOPs per nanosecond.

## Threads, warps, CTAs

An SM does not run threads one at a time.
It runs them in groups of 32 that execute the same instruction together, called **warps**.
One thread of a warp is a **lane**.

A **CTA** (cooperative thread array, or thread block) is a group of up to 1024 threads that is placed on one SM and stays there until it finishes.
Threads of one CTA can share memory on the SM and wait for each other.
Threads of different CTAs can only meet in memory that all SMs reach.

An SM holds up to 64 warps at once and switches between them at no cost.
When one warp waits for data, another one issues its next instruction.
This is how a GPU hides latency: not by making the wait shorter, but by having something else to do.

A launch asks for a number of CTAs.
If there are more CTAs than fit on the SMs, the rest wait until a running CTA exits.
A CTA that has a place on an SM is called **resident**.
This matters for a megakernel, where CTAs wait for each other: a CTA that spins on the result of one that is not resident waits forever.
So Obelisk launches one CTA per SM, and never more CTAs than there are SMs.

## The memory hierarchy

| Memory    | Size               | Who sees it      | Latency (cycles)            |
| --------- | ------------------ | ---------------- | --------------------------- |
| Registers | 256 KB per SM      | one thread       | none to speak of            |
| SMEM      | up to 227 KB per CTA | one CTA        | about 30                    |
| L2        | 50 MB              | the whole GPU    | about 260 (near), 410 (far) |
| HBM       | 80 GB              | the whole GPU    | about 660                   |

The latencies were [measured on an H800](https://arxiv.org/abs/2501.12084), a close relative of the H100.
Read them as orders of magnitude.

### Registers

**Registers** hold the values that a thread computes with.
An SM has 65,536 registers of 32 bits, and all resident threads divide them among themselves.
One thread can use at most 255.

The division is where the trade-off lies.
With 384 threads on the SM, each can have at most 170 registers if they all get the same number.
If a thread needs more values than it has registers, the compiler **spills** them: it writes them to memory and reads them back.
A spill inside an inner loop can cost more than the arithmetic it supports.
[Register Spilling](./RegisterSpilling.md) explains why, and how to find out whether a kernel does it.

Register counts are normally fixed for the whole launch, and equal for all threads.
Hopper adds an instruction that lets a group of 128 threads give registers back, and another group take them.
The count must be a multiple of 8 between 24 and 256.
We will need this in [mkgen](../compiler/05-mkgen/mkgen.md).

### SMEM

**SMEM** (shared memory) is a small, fast memory on each SM that the program manages itself.
Nothing enters or leaves it unless an instruction says so, which is what makes it useful to a compiler: its contents are known statically.
A CTA can use up to 227 KB on Hopper.

SMEM is the place where tiles wait before they are multiplied.
A `128 x 64` tile in `bf16` takes 16 KB, so an SM can hold about a dozen of them.
That small number is behind most choices of tile size and pipeline depth.

### L2 and HBM

**HBM** (high-bandwidth memory) is the main memory, where whole tensors live.
All traffic to it passes through the **L2 cache**, which all SMs share.

The L2 has two roles for us.
The first is reuse: when 32 SMs read the same tile at about the same time, HBM is read once and the other 31 reads are served by the L2.
Tasks that share tiles should therefore run close to each other in time.
The second is communication: the L2 is the closest place where two SMs can meet, so this is where the counters behind our Events live in practice.

The L2 is a cache, so a tile that is not read soon can be evicted to HBM.
A consumer that starts long after its producer pays for a full round trip.

## The tensor cores

Each SM has four **tensor cores**, units that multiply small matrices.
They provide nearly all of the arithmetic of the GPU.
The FP32 units, which do the elementwise math, are far slower but run at the same time.

On Hopper the tensor cores are driven by a **warpgroup**: four consecutive warps, or 128 threads, that issue one instruction together.
The instruction is called WGMMA (warpgroup matrix multiply-accumulate).
For `bf16` it computes

```text
C[64, N] += A[64, 16] @ B[16, N]        N is a multiple of 8, up to 256
```

Three properties matter to the compiler:

1. **The inputs can come directly from SMEM.** They do not have to pass through registers first.
2. **The accumulator `C` lives in registers**, in `f32`. A warpgroup that owns a `64 x 128` tile holds 8192 values, or 64 registers per thread. This limits how large an output tile can be.
3. **It is asynchronous.** The threads start the multiplication, and wait for it later. In between they can do other work, for example sum the squares of the same tile for an RMSNorm.

## The TMA

Somebody has to bring the tiles into SMEM.
With ordinary instructions, threads load a tile from HBM into registers and store it to SMEM.
This occupies registers and issue slots for data that nobody computes with.

Hopper has a dedicated unit on each SM, the **TMA** (tensor memory accelerator).
One thread asks for a tile, and the TMA copies it in the background.
A **descriptor**, prepared once by the host, tells the TMA everything about the tensor: its address, shape, strides, element type and the size of the tile.
The request itself then only names the coordinates of the tile and the place in SMEM.

Two features are worth knowing:

- **Out-of-bounds elements read as zero.** The last tile of a tensor whose size is not a multiple of the tile size needs no branch. This is what makes a symbolic batch size cheap.
- **Swizzling.** SMEM is divided into banks, and two lanes that hit the same bank at once must take turns. The TMA can permute the elements within a tile so that the access pattern of the tensor cores spreads evenly over the banks.

## Why asynchrony pays

Let's put the pieces together for a Task that computes a `128 x 128` output tile, 64 elements of the summed axis at a time.
One step loads two tiles of 16 KB and multiplies them.

- **Loading:** 32 KB at 25 bytes per nanosecond take about 1300 ns.
- **Multiplying:** `2 x 128 x 128 x 64` FLOPs, or 2.1 million, take about 280 ns.

If the SM first loads and then multiplies, a step takes 1580 ns and both units spend much of it idle.
If the next tiles are loaded while the current ones are multiplied, a step takes as long as the slower of the two:

```text
one after the other        overlapped
load  [ k=0 ]     [ k=1 ]      load  [ k=0 ][ k=1 ][ k=2 ]
mma          [k=0]       [k=1] mma          [k=0]  [k=1]  [k=2]
```

The load is still the slower one.
It gets shorter only when tiles come from the L2 instead of HBM, that is, when Tasks share them.

To overlap, SMEM must hold tiles that are being filled next to tiles that are being read.
This is a **ring buffer**: with four slots, the loader can be up to four steps ahead, and a slow response from memory does not stop the tensor cores.

## Barriers: waiting inside an SM

Overlapping work needs a way to say "this tile is ready" and "this slot is free again".

The simplest tool is a **barrier** over the whole CTA: no thread continues until every thread has arrived.
It is correct and wasteful, because it also stops threads that have nothing to do with the tile.

Hopper has a finer tool, the **mbarrier**, an 8-byte object in SMEM.
It counts two things: arrivals of threads, and bytes written by the TMA.
When both reach the expected number, it flips to its next **phase**, and everyone who waits for that phase continues.
A thread that starts a copy says how many bytes to expect, and the TMA reports them as they land.
The consumer waits on the mbarrier, and no thread has to watch the transfer.

One slot of a ring buffer needs two of them:

```text
full:   the loader's copy has arrived       (counts bytes)    the consumer waits on it
empty:  the consumer has read the tile      (counts threads)  the loader waits on it
```

Between SMs neither tool works, since both live on one SM.
There we use counters in global memory, as described in [Runtimes](../runtime/Runtimes.md).

| Who waits for whom           | Tool                    | Where it lives |
| ---------------------------- | ----------------------- | -------------- |
| All threads of a CTA         | CTA barrier             | the SM         |
| Some warps for a tile        | mbarrier                | SMEM           |
| A Task for Tasks elsewhere   | counter (our Event)     | L2 / HBM       |

## Fences: when is a write visible?

A barrier says that something has *happened*.
A **fence** makes sure that others can *see* it, in the right order.

The TMA and the tensor cores do not reach memory through the same path as ordinary loads and stores.
NVIDIA calls the two paths the **async proxy** and the **generic proxy**.
Each path is ordered in itself, but nothing orders one against the other unless we ask for it, with a **proxy fence**.

This matters in two places:

1. **Registers to SMEM to HBM.** Threads write a result tile to SMEM (generic), and the TMA then reads it (async). Without a fence between them, the TMA may copy old contents.
2. **HBM to another SM.** The TMA stores a tile (async), and a thread then advances an Event (generic). The thread must first wait until the store has reached global memory, and then fence, or a consumer could see the counter before the data.

The second case is easy to get wrong.
Waiting until the TMA has *read* its source in SMEM is enough to reuse the slot, but not enough to signal.

These mistakes are silent and rare, so no test finds them reliably.
Obelisk therefore puts the order into the IR, where a store returns a token that must be waited for before the Event is signalled, and the verifier checks it.

## Summary

| Fact                                              | Consequence in Obelisk                                       |
| ------------------------------------------------- | ------------------------------------------------------------ |
| 295 FLOPs per byte of machine balance             | Fuse, so that intermediate tensors never reach HBM           |
| Latency of hundreds of cycles                     | Load tiles several steps ahead                               |
| 227 KB of SMEM                                    | Tile sizes and pipeline depths are bounded, and always static |
| 65,536 registers, shared by all threads           | Warps with different jobs get different register budgets     |
| SMs share only global memory                      | Events are counters, and each one costs a round trip to the L2 |
| Resident CTAs only                                | One CTA per SM, launched once                                |

## Sources

- SM count, L2, registers, shared memory, tensor cores: NVIDIA, [Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).
- Memory size, 3.35 TB/s, tensor core throughput: NVIDIA, [H100 product page](https://www.nvidia.com/en-us/data-center/h100.html). It lists 1979 teraFLOPS for `bf16` with sparsity; dense is half of that.
- 227 KB, 1024 threads per block, 255 registers per thread, 65,536 registers per SM: [CUDA Programming Guide, Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).
- TMA, mbarrier, proxies: [CUDA Programming Guide, Asynchronous Copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html).
- WGMMA, `setmaxnreg`: [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). Warpgroups and warp specialization in practice: [FlashAttention-3](https://arxiv.org/abs/2407.08608).
- Latencies: [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking](https://arxiv.org/abs/2501.12084), measured on an H800 PCIe.
