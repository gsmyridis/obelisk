# Register Spilling

A kernel that spills registers computes the right result, only slower.
So no test of its output notices, and we have to look for spills on purpose.
This document explains what a spill is, why it costs time, why PTX cannot show it reliably, and how to see it on a laptop without an NVIDIA GPU.

[GPU Architecture](./GPUArchitecture.md) introduces registers, warps and the memory hierarchy.

## What a spill is

A value is **live** from the moment it is computed until its last use.
All values that are live at the same time need a register each, and their number is the **register pressure**.

```text
a = load(0)        live: a
b = load(1)        live: a b
c = load(2)        live: a b c      <- pressure 3
d = a + b          live: c d
e = c * d          live: e
```

If a thread may use only two registers, `a`, `b` and `c` do not fit.
The compiler first looks for another order of the instructions.
Here there is one: if the addition moves up, `a` and `b` are free before `c` is loaded.

```text
a = load(0)        live: a
b = load(1)        live: a b
d = a + b          live: d
c = load(2)        live: c d        <- pressure 2
e = c * d          live: e
```

When no order helps, a value is **spilled**: it is written to memory, and read back before its next use.

```text
store slot, a      <- spill store
...                   the register of `a` holds something else
a = load slot      <- spill load
```

The slots are in **local memory**.
The name says who can see it, one thread, and not where it is: [local memory is a part of the GPU's main memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#local-memory), so HBM.

### Where the limit comes from

An SM has 65,536 registers of 32 bits for all its threads, and one thread can use at most 255.
What a thread may use is therefore a decision, made before the kernel starts:

| Threads on the SM | Registers for each, if all get the same |
| ----------------- | --------------------------------------- |
| 256               | 255 (the most one thread can use)       |
| 384               | 170                                     |
| 512               | 128                                     |

More threads hide more latency, and fewer threads can hold more values.
A spill means that the kernel asked for more than its side of this bargain.

## Why it is bad for performance

Reading a register costs nothing worth counting.
A spilled value costs time in four ways.

1. **Latency.** Local memory is normally cached in L1 and L2 ([an older guide of NVIDIA](https://academicweb.nd.edu/~zxu2/acms60212-40212/CUDA_C_Programming_Guide.pdf) says so, the current one does not mention it). L1 is the same physical memory as SMEM, so even the best case is tens of cycles instead of none. A miss goes to the L2, which takes hundreds of cycles, or to HBM.
2. **Instructions.** Each store and load takes a turn of its warp and of the units that access memory. Those units also serve the loads that the kernel is about.
3. **Room in L1.** An SM has 256 KB that SMEM and L1 share. A CTA that takes 227 KB as SMEM leaves at most 29 KB. One slot of 4 bytes takes 1 KB for 256 threads, so about 29 slots per thread fill what is left, and further ones push each other out.
4. **Bandwidth.** What falls out of L1 travels to the L2 and perhaps to HBM. In a decode step, HBM is what limits the speed, and there the slots compete with the weights.

**Where the spill is matters more than its size.**
A value that is stored once before a loop and loaded once after it is hard to measure.
The same 4 bytes inside the stream loop are paid for in every step of every Task.
The values that live through the stream loop are the accumulators and what surrounds them, so this is also where the pressure is highest.

A megakernel adds a risk of its own.
All task families share one program and one register limit, so a value that one family keeps occupies a register while the others run.
Kernels that fit when compiled alone can spill when they are put together, which [has happened to us](../compiler/05-mkgen/mkgen.md#keeping-values-out-of-registers).

We have not measured what a spill alone costs.
On 27 December 2026, decode megakernels that spilled 8 to 64 bytes per thread ran on an H100 next to versions that spilled nothing, but other things had changed too, and most differences were within the noise.
We treat every spill as an error because the cost depends on where it lands, and because it says that the register budget was wrong.

## What PTX can tell us

Our kernels are compiled in two steps:

```text
Mojo  --->  PTX  --->  machine code
      mojo       ptxas, or the same assembler inside the GPU's driver
```

PTX is a text, so it can be searched.
Three searches are useful, and the tests that audit our PTX do all of them.

**Accesses to local memory.**

```text
st.local.f32 [%rd5+4], %f1;
ld.local.f32 %f2, [%rd5+4];
```

They mean that something was placed in memory before registers were even considered.
The usual reason is an array that is indexed by a value known only at run time: registers have no addresses, so such an array cannot live in them.
For an accumulator this would be a disaster, and it is the case that the audit is for.

**The declared limit.**
`.maxnreg 200` says how many registers a thread has at launch.

**The moves.**
On Hopper, `setmaxnreg.dec` and `setmaxnreg.inc` hand registers from one warpgroup to another.
They need `.maxnreg`, as we will see.

## Why PTX is not enough

The reason is the order of the steps.
**PTX is written before registers are assigned, and a spill is a result of assigning them.**

PTX uses [virtual registers](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parameterized-variable-names): every value gets a new name, and there are as many names as anyone wants.
`ptxas` maps them to the real ones.
If they do not fit, it adds the spill stores and loads to the machine code, and the PTX stays as it was.

This makes a search in PTX wrong in both directions.
All numbers below come from `ptxas` 13.5 for `sm_90a`.

### It misses real spills

This happened to us with an attention kernel.
Its PTX has no access to local memory, and the audit passed.
On the H100 the driver reported 8 bytes of local memory.

The same PTX, assembled with different limits (and without `setmaxnreg`, so that one limit holds for the whole kernel):

| Registers allowed | Registers used | Spill stores | Spill loads |
| ----------------- | -------------- | ------------ | ----------- |
| 40                | 40             | 112 bytes    | 152 bytes   |
| 64                | 64             | 4 bytes      | 4 bytes     |
| 72                | 72             | 0            | 0           |
| 128               | 92             | 0            | 0           |

The text is the same in every row, apart from the limit.
So whether a kernel spills is not a property of its instructions, but of the instructions, the limit and the assembler together.

### It reports spills that are none

| Kernel                                           | `.local` accesses in the PTX | Local memory after assembly | Spilled |
| ------------------------------------------------ | ---------------------------- | --------------------------- | ------- |
| 16 numbers in an array, one picked at run time   | 17                           | 0 bytes                     | 0       |
| 256 numbers in an array, one picked at run time  | 257                          | 1024 bytes                  | 0       |

The assembler kept the small array in registers after all.
The large one does live in local memory, and is slow for the same reasons, but no register was spilled.
Raising the register limit would not help there. Not using such an array would.

### Counting names does not help either

The attention kernel declares 1,033 virtual registers of 32 bits, and the assembler is happy with 92.
Most names are live for a few instructions only.

One can compute which values are live at each point of the PTX.
This is a good way to find out *what* occupies the registers.
But it is an estimate, because the assembler reorders instructions, merges values and computes some of them again instead of keeping them.

### It does not show an ignored instruction

The 8 bytes had a second bug behind them.
The PTX contained `setmaxnreg.dec 168` and `setmaxnreg.inc 232`, so it looked as if the threads had plenty.
The assembler said otherwise:

```text
(C7508) Potential Performance Loss: 'setmaxnreg' ignored; unable to determine register count at entry.
Used 64 registers
```

Without `.maxnreg` it did not know how many registers there were to move.
It ignored both instructions, chose 64 for all threads, and spilled.
With `.maxnreg` in place it honours them, and nothing spills.

A related remark, C7507, means that a warpgroup needs more registers than it was told to shrink to.

## Asking the assembler

Only the assembler knows the answer, so we ask it.
There are two places where one runs.

- **The GPU's driver** assembles the PTX when a kernel is loaded. It can be asked afterwards for the registers and the local memory of each kernel. Its answer is about the code that really runs, but it needs the GPU.
- **`ptxas`**, the command-line tool of CUDA, does the same work offline. Assembling is ordinary compilation, so **it needs no GPU**.

### Why Docker

NVIDIA ships `ptxas` for Linux and Windows, but not for macOS.
Docker runs a small Linux on the Mac, and `ptxas` runs in it.
The image is a plain Ubuntu without CUDA: `ptxas` is one program from NVIDIA's Python package `nvidia-cuda-nvcc`, in a folder that the container can see.
It is built for x86, so on Apple silicon Docker has to translate it (`--platform linux/amd64`).

```sh
docker run --rm --platform linux/amd64 \
    -v "$PWD:/ptx" -w /ptx -v /path/to/folder/of/ptxas:/cuda:ro \
    ubuntu:24.04 /cuda/ptxas -arch=sm_90a -v kernel.ptx -o /dev/null
```

`-arch` is `sm_90a` for Hopper and `sm_100a` for Blackwell.
The [README](../../README.md#build-and-test) shows how to let the tests do this for every kernel they compile.

What this changes is the price of a look.
A spill used to appear in the first minutes of a rented GPU, and now it appears on the laptop.
It also makes experiments cheap: the table of limits above took one command per row.

### Reading the report

For the attention kernel, before the fix:

```text
Function properties for qwen3_baseline_k2
    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
Used 64 registers, used 1 barriers, 8 bytes cumulative stack size
```

- **Spill stores and loads** are the answer: both must be 0. They count bytes per thread over the instructions in the code, not over how often these run. A spill in a loop costs its bytes in every round.
- **Stack frame** is the local memory that each thread reserves. It also contains arrays, so it can be larger than 0 without a spill. This is the number that the driver reports, which is why the GPU said 8 bytes and not 4.
- **Used registers** is the number at launch. If `.maxnreg` is declared and `setmaxnreg` is used, it repeats what we declared, and says nothing about what a role needs.
- **Remarks with C7507 or C7508** mean that the register moves were ignored.

A spill is not an error to `ptxas`, and it exits with 0.
For a script, `-warn-spills -Werror` turns it into one.
The two remarks are not warnings, so they have to be searched for in the output.

### What it does not tell us

- **The version may differ.** The driver has its own assembler, and another version may assign registers in another way. For the attention kernel both gave 64 registers and 8 bytes. That is one kernel, so the check on the GPU stays.
- **It gives no time.** Whether a spill matters is a question for a benchmark.
- **It only sees what it is given.** Our tests assemble small graphs. A larger model has other tiles and other pressure, and has to be assembled itself.

## Which check finds what

| Check             | Needs           | Array in memory | Spill | Ignored `setmaxnreg`       |
| ----------------- | --------------- | --------------- | ----- | -------------------------- |
| Search in the PTX | nothing         | yes, but may be a false alarm | no | only a missing `.maxnreg` |
| `ptxas`           | Linux, or Docker | yes            | yes   | yes                        |
| The driver        | the GPU         | yes             | yes, but not apart from an array | we do not ask for it |

The first is instant and catches gross mistakes, the second decides, and the third confirms it for the code that runs.

## When a kernel spills

In the order in which to try:

1. **Check that the limit is the intended one.** Look for the remarks first. Our first spill was a missing declaration.
2. **Shorten lifetimes.** Load a value later, or compute it again instead of keeping it. An address computed from the SM's number costs a few cycles, and a register held through all layers costs one in every kernel.
3. **Keep less at once.** A smaller tile per thread has fewer accumulators, and a smaller window has fewer loads on their way.
4. **Give each thread more registers.** This means fewer threads, or taking them from a warpgroup that needs fewer.

After each change, assemble again.
