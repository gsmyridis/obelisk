# The GPU of a Mac

An Apple GPU differs from a data center GPU in ways that change what a compiler should do.
This document says how, with numbers that we measured on one machine: an M4 Max with 32 GPU cores (family Apple9) and 36 GB of memory, on macOS 27.2.
[The next document](./Design.md) explains what we concluded from them.

## The parts

| Metal's word | NVIDIA's word | On an M4 Max |
| --- | --- | --- |
| GPU core | SM | 32 |
| threadgroup | what one SM runs together (a CTA) | up to 1024 threads |
| SIMD group | warp | 32 threads, called *lanes* |
| threadgroup memory | SMEM | 32 KB for a kernel |
| device memory | HBM | the memory of the Mac, up to 410 GB/s on paper |

There are three large differences.

**One memory.** The CPU and the GPU use the same memory chips.
Nothing has to be copied to the GPU, and its caches bring data closer without being told.
There is no engine that copies tiles in the background, as the TMA unit of an H100 does.

**No unit for matrix products.** Metal has an operation in which the lanes of a SIMD group multiply 8 x 8 matrices together, but as far as we know the family Apple9 runs it on its ordinary arithmetic units.
It is still useful, because the lanes then share what they loaded. At best we measured 6.0 T multiply-adds per second with it, and 4.9 T with ordinary ones.

**No promise of progress.** An SM of an NVIDIA GPU keeps running its threads while others wait in a loop.
Metal does not say that two threadgroups of a dispatch ever run at the same time.
It may finish one before it starts the next.
A kernel that waits in a loop for another threadgroup may therefore wait forever.
On this M4 Max it worked in every run of ours, but no document allows us to rely on it.

## Reading weights

To generate a token, a model reads each of its weights once and does very little with it.
So we first asked how fast 2.47 GB of weights can be read, with the matrix sizes of Llama 3.2 1B in `bf16` and nothing but the products.

- The best loops read **387 to 392 GB/s**, 95% of the number on paper. We use 387 GB/s as the limit in all comparisons.
- One core alone reads about 40 GB/s, so about ten cores could use up all of the bandwidth. What counts is that loads are always on their way.
- A whole step takes 6.53 to 6.59 ms this way, or 375 to 379 GB/s, because of the time between dispatches.

How a loop holds its loads matters more than how it multiplies:

| What we tried | Time for the weights of Llama 3.2 1B |
| --- | --- |
| 4 matrix rows for each SIMD group, 8 SIMD groups on a core | 6.53 to 6.59 ms |
| 2 rows, 16 SIMD groups | 6.58 ms |
| 1 row, 8 SIMD groups: too few loads on their way | 7.56 ms |
| 4 rows, 24 SIMD groups: too many registers | 6.92 ms |
| the input copied to threadgroup memory or registers first | 8.00 ms |

In all of them the weights of one output are next to each other in memory, and the 32 lanes of a SIMD group read one stretch of it together.

**Weights of 4 bits** in the format MXFP4 were read at 377 to 381 GB/s, the same speed, when a few shifts turn a code into a number.
Looking codes up in a table reached 362 GB/s at best.
With 8 rows for each weight, arithmetic is the limit instead: decoding is then half of the time of a large product.

**The last cache in front of the memory** is shared by all cores.
Regions of up to 16 MB were read at 1.6 to 2.2 TB/s, and one of 512 MB at 394 GB/s.
So it pays if all cores need the same weights at about the same time.

## Launching and waiting

| What | Time |
| --- | --- |
| One dispatch after another in a serial encoder | 1.2 us |
| One dispatch behind a barrier in a concurrent encoder | 1.5 us |
| The CPU's work for one dispatch | 0.1 to 0.4 us |
| Sending a command buffer and waiting for it | 127 us |

The last line is why the next step has to be started before the result of this one is known.
A step of Llama 3.2 1B has about 100 dispatches, so launching costs at most 0.15 ms of its 6.7 ms.

Without any barriers between the products, the step became *slower*: 7.9 to 8.0 instead of 6.6 ms.
Many kernels then run on a core at once and compete for its caches and registers.

After about a second without a run, macOS takes the memory of a model back from the GPU.
Getting it back takes the next run about 50 ms for the 2.5 GB of Llama 3.2 1B and 180 ms for the 12 GB of GPT-OSS 20B.

## One kernel that stays on the GPU

We also measured what a megakernel would gain.
One kernel ran all 65 products of the step, and its 32 threadgroups waited for each other in a loop after each product.
The control was the same code as 65 dispatches with barriers.

| | First run | Second run |
| --- | --- | --- |
| 65 dispatches | 6.593 ms | 6.580 ms |
| one kernel | 6.435 ms | 6.391 ms |

One kernel is 2.4 to 2.9% faster.
Each loop gave up after 2 million looks, and none ever did.
In whole models it [gains more](../performance/Choices.md#a-megakernel-also-on-a-mac), because these have more and smaller kernels.

## Attention

Attention reads the cached keys and values of a few query heads.
With few tokens it is limited by the latency of one dispatch, and with many by how many cores read.
Splitting the tokens of a head into 4 parts, which a second dispatch merges, gives these times for one layer of Llama 3.2 1B:

| Cached tokens | one part | best split |
| --- | --- | --- |
| 32 | 5.8 us | |
| 256 | 10.9 us | 8.0 us |
| 1024 | 42.0 us | 19.0 us |
| 4000 | 151.0 us | 50.6 us |

## Power

The GPU slows down if it gets too little power.
With a charger of 65 W, products of 4-bit matrices became 13% slower within 45 s, while the battery was drained as well.
So the [benchmark](../../bench/mac/README.md) rests between runs, and notes what flows into the battery.

## What these numbers do not say

They come from one machine. An M3 has the same family, but other numbers of cores and other memory.
The M5 has matrix units in its cores, which this target does not use.
