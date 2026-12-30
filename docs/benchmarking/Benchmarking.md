# Benchmarking

A benchmark answers a question, and most misleading benchmarks answer a different one than the reader thinks.
Our question is: *how fast does an engine generate text for a small number of sequences, and how far is that from what the hardware allows?*

This chapter explains what is measured, why in this way, and what the numbers do not say.

## What happens when a model generates text

A language model generates one token at a time.
Answering a request has two phases:

1. **Prefill.** The model processes the prompt, and stores the keys and values of its tokens in the KV cache. All tokens of the prompt are known, so they can be processed together. This phase does much arithmetic per byte of weights and tends to be compute-bound.
2. **Decode.** The model produces the remaining tokens. Each depends on the one before, so there is one run of the model per token, a **step**.

```text
request                                                          done
   │  prefill (64 tokens at once)  │ step │ step │ step │ ... │ step │
   └───────────────────────────────┴──────┴──────┴──────┴─────┴──────┘
                                   ▲      ▲
                              token 1    token 2
```

Obelisk's first goal is decoding with 1 to 16 sequences.
It is the hardest case for a chain of separate kernels: the kernels are short, so the gaps between them weigh most.

## The four times

- **TTFT, time to first token:** from the request to the first token. It contains the wait in a queue, the prefill, and one choice of a token.
- **ITL, inter-token latency:** the time between two consecutive tokens. There is one value per gap, so one can look at the distribution. A reader notices the slow ones.
- **TPOT, time per output token:** the average time per token after the first. One number per request.
- **End-to-end latency:** the time for the whole answer. For `N` tokens it is `TTFT + (N - 1) x TPOT`.

And from the point of view of the machine:

- **Throughput:** tokens per second over all sequences. For a batch of `B` that decodes in step, it is `B / TPOT`.

For long answers TPOT decides, and for short answers to long prompts TTFT does.
There is no single "speed" of an engine.

## The roofline: how fast could it be?

"2.1 ms per token" means little without knowing what is possible.
So we compute the least time that a step can take on the given hardware.

In a step, each sequence contributes one row to every matrix product.
Every weight must be read from HBM, because all of them together are much larger than the L2 cache.
For attention, the keys and values of all previous tokens of each sequence must be read too:

```text
bytes per step  =  W  +  B x C x V

W   bytes of the weights that a step reads
B   sequences in the batch
C   tokens in the cache, on average over the measurement
V   bytes of keys and values per token
```

For Qwen3-1.7B in `bf16`:

- `W` = 3.44 GB.
- `V` = 2 (keys and values) x 28 layers x 8 heads x 128 elements x 2 bytes = 114,688 bytes.
- With prompts of 64 tokens and 1024 generated ones, `C` = 64 + 1024 / 2 = 576. So `C x V` = 66 MB per sequence.

The H100 SXM reads at most 3.35 TB per second, which gives the **memory-bandwidth roofline**:

| `B` | Weights | Cache   | Fastest step |
| --- | ------- | ------- | ------------ |
| 1   | 3.44 GB | 0.07 GB | 1.047 ms     |
| 4   | 3.44 GB | 0.26 GB | 1.106 ms     |
| 16  | 3.44 GB | 1.06 GB | 1.343 ms     |

And the arithmetic?
A step performs about 2 FLOPs per weight and sequence, so 3.44 GFLOPs for one sequence.
The tensor cores would need 3.5 µs for it, 300 times less than the memory.
At these batch sizes, decoding is a memory benchmark.

An engine's distance from the roofline is `roofline / measured`.
The best that we measured is [62%](./Results.md), and 100% is out of reach: the peak bandwidth is itself a theoretical number, layers must wait for each other, and at every dependency the memory runs empty for a moment.
But the fraction says how much is left to gain, and it can be compared between batch sizes and GPUs, which milliseconds cannot.

## Why throughput and latency pull apart

Look at the formula again.
The weights are read once per step, no matter how many sequences share them.
From `B = 1` to `B = 16`, the fastest step gets 28% longer and produces 16 times as many tokens.

```text
                 fastest step     tokens per second     each user sees
B = 1            1.047 ms           955                 955 tokens/s
B = 16           1.343 ms         11,900                745 tokens/s
```

So a server that is paid per token wants large batches, and each user gets slower for it.
The effect does not go on forever.
The cache grows with `B`, and at 52 sequences of this length its traffic equals that of the weights.
From there on, a larger batch mostly adds time.
Without the weights, the limit is `3.35 TB/s / 66 MB`, or about 51,000 tokens per second.

This is why a result without its batch size is meaningless, and why an engine can win at `B = 1` and lose at `B = 16`.

## Measuring TPOT from the outside

The obvious way is to stream the tokens and note when each one arrives.
This fails for two reasons.
Servers often send several tokens in one message, so the gaps between messages are not the gaps between tokens.
And an engine that is a library, not a server, has no stream at all.

We use a difference instead.
Let `T(n)` be the time from handing over a batch of prompts until `n` tokens have been generated for each:

```text
T(1)  =  overhead + prefill + first token
T(N)  =  overhead + prefill + first token + (N - 1) steps

TPOT  =  (T(N) - T(1)) / (N - 1)
```

Everything that we do not want to measure appears in both runs, and cancels.
Every engine can be measured like this, with the same clock and the same code.

The rest is care:

- **The two runs alternate**, so that a GPU that warms up and slows down affects both.
- **A long run makes noise small.** With `N` = 1024 the difference spans 1023 steps. If `T(1)` varies by 5 ms, TPOT changes by 0.005 ms.
- **The first repetitions are discarded.** They contain compilation and caches that fill up.
- **We report the median**, and keep all samples.

What the method cannot see is the distribution of the gaps.
A step that takes ten times longer once in a while disappears in the average.

## First check that it is right, then measure

A kernel that reads a tile before it is written is *faster* than a correct one, because it does not wait.
Missing synchronization, a skipped layer or a truncated cache all improve the time.
So a benchmark of a compiler that does not look at the output rewards bugs.

Before a batch size is timed, the engine should therefore agree with a trusted, slow implementation.
It always picks the most likely token (greedy decoding), so that there is nothing random to explain a difference.

Demanding identical text would be too strict.
Two correct programs add numbers in different orders and round differently.
When the two best tokens are almost equally likely, either choice is right, and after it the two texts have nothing to do with each other.
Comparing the texts up to their first difference would work, but then an early near-tie ends the comparison.

So the engine does not continue its own text.
It is fed a text that the trusted implementation wrote, as long as the longest timed run, and we look at the token that it predicts after *every* position.
One difference then has no effect on the next position.
A prediction counts as equal if the trusted implementation finds it almost as likely as the best token.
A few may miss that margin because of rounding, but none by far.
Anything else is a failure and not a result.

This check runs for Obelisk.
MPK decodes in a loop on the GPU and cannot be fed a text, so it gets the weaker comparison up to the first difference.
Production servers such as vLLM are not checked.

The check has limits.
It sees the predicted tokens and not the numbers behind them, and what counts as "almost" and "a few" is an estimate so far.
It catches a broken kernel, but it does not prove that a kernel is right.
For some properties, such as the absence of races, a proof at compile time is worth more than any test, which is why the [task graph](../compiler/04-mkt/mkt.md) has a verifier.

## What makes two engines comparable?

Two numbers can be compared if everything is equal except the thing in question:

- **The same work.** The same model, element type and lengths. Each engine must produce exactly `N` tokens, and may not stop early at an end-of-text token.
- **No memory of the previous run.** Many servers recognize a prompt that they have seen and skip its prefill. Each run gets new random prompts.
- **The same hardware.** An H100 exists with 3.35 TB/s and with 2.0 TB/s. In a memory benchmark this difference is larger than any between engines. Macs of one name differ too: an M4 Max has 32 or 40 GPU cores, so numbers that others publish [say little about ours](Results.md#against-metalrt).
- **A fair configuration.** Each engine runs as its authors intend it for production, with its own optimizations on. A comparison with an engine that was set up badly says something about the setup.
- **The same machine, or a measure of the variation.** Two rented H100s differ. Our reference engine varied by 3 to 4% between machines. A gap smaller than that is not a result.
- **Several starts, in turns.** The same engine on the same machine is a little faster or slower after each start. So the engines take turns over several rounds, and every other round runs in reverse order. Each round gives one ratio between two engines, and from these we compute a 95% confidence interval. If it contains 1, a new start could explain the difference.
- **Recorded versions.** Engines change every week. The model is pinned to one revision too.

### What Obelisk's numbers do not show

- **TTFT.** On NVIDIA GPUs, Obelisk has no prefill. It feeds the prompt token by token, as if it were generating it. For 64 tokens at about 2.1 ms, the first token takes about 135 ms, where a real prefill processes the whole prompt in one run. The subtraction removes this from TPOT, but **Obelisk's TTFT, and end-to-end latency, must not be compared with other engines today**.
- **A server under load.** All sequences of a batch start and end together. Real requests come and go, and an engine that serves them has to schedule them. Obelisk does not have this part.
- **Sampling.** Always taking the best token is cheaper than drawing a random one.

## Is the megakernel worth it?

A comparison with other engines mixes many causes: other kernels, other tiles, another server.
It cannot tell whether running everything in one program was a good idea.

For this, Obelisk generates the same Tasks twice: as one megakernel, and as one kernel per Task family, launched one after the other.
The tiles and instructions are identical, so the difference is what the megakernel gains.
On Qwen3-1.7B (H100 SXM, prompt 64, decode 1024, `bf16`, greedy):

| TPOT             | `B` = 1         | `B` = 4         | `B` = 16        |
| ---------------- | --------------- | --------------- | --------------- |
| roofline         | 1.047 ms        | 1.106 ms        | 1.343 ms        |
| megakernel       | 2.108 ms (50%)  | 2.313 ms (48%)  | 2.920 ms (46%)  |
| separate kernels | 2.290 ms (46%)  | 2.450 ms (45%)  | 3.085 ms (44%)  |

Both were measured on the same machine, one after the other, as the median of 5 repetitions.
A step of the megakernel takes 5 to 8% less time.

The more interesting number is the other half: at 50% of the roofline, the memory delivers only half of what it could.
Such a comparison, of one engine with itself and one change, is how that half can be found.

## Where does the rest of the time go?

A decode step is as fast as it can be if HBM delivers weights at full speed from beginning to end.
Whatever keeps it from that is a **bubble**.
To find them, a megakernel can be emitted that records when each of its Tasks ran, and one step becomes a timeline with a row per SM.

The time of every SM is divided completely into these parts:

| Part | The SM | What would help |
| --- | --- | --- |
| compute | has what it needs | |
| waiting for input | waits for Tasks of other SMs | finer Events, or loading weights before the input is there |
| no task | has nothing to do in this kernel | more Tasks, if HBM is not busy without it |
| first load | has its input, but the first pages are still on their way | loading for the next Task during the current one |
| waiting for pages | computes faster than pages arrive | nothing, if HBM is at its limit |
| store | has its result, but other SMs cannot see it yet, and its next Task has not started | |
| switch, launch | is between two Tasks, or has not started | |

The Tasks of an SM can overlap: it loads for the next one while it computes and stores the current one.
Each moment is then counted once, for the Task whose result is being computed.
A store that happens behind the next Task therefore costs nothing.

An idle SM is not a loss by itself.
If the other SMs keep HBM busy, the step takes as long as it would without the idle one.
So these parts are read next to two numbers about HBM: how long the weights take at the peak bandwidth, and for how long no SM was loading weights at all.
The second is lost time, whoever caused it.

Three limits of the picture:

- **Recording costs time.** The recorded megakernel is benchmarked next to the ordinary one, and the difference is what recording costs. For Qwen3-1.7B that was 2.5 to 6.6%.
- **The bandwidth is an estimate.** Single loads are not recorded. The bytes of a Task are spread evenly from the moment its input is ready to its last page. KV caches are not counted.
- **Attention is one block.** Its loads and its arithmetic are not told apart, and both count as compute.
