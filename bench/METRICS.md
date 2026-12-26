# Metrics

`harness/measure.py` records raw samples, `harness/metrics.py` derives every number from them, and
`harness/report.py` shows them. This file defines the numbers and says when they can be compared.

A run decodes **batches**: B prompts of `prompt_len` random tokens are sent together, and each must
produce exactly N = `decode_len` tokens. The next batch starts when the last one is complete. There
are two passes per batch size. Warmup repetitions come first and are discarded.

| pass | what is timed | repetitions |
|---|---|---|
| differential | whole batches that generate 1 token and N tokens, without streaming | `repeats` |
| latency | whole batches that generate N tokens, noting each arrival of output | `latency_repeats` |

The passes are separate because streaming can slow an engine down: a server builds and sends a
message per token.

## Definitions

**Differential TPOT** (time per output token) is the headline number:

    (T(N) - T(1)) / (N - 1)

T(n) is the wall time of a batch that generates n tokens per sequence. Request overhead, prefill
and the first token are in both runs and cancel, so it is the time of a decode step alone, measured
in the same way for every engine. There is one sample per repetition, and tables show the median.

- **Decode throughput** = B / median differential TPOT.
- **Share of the roofline** = roofline / median differential TPOT. The roofline is the time to read
  the weights and the KV cache once at the datasheet HBM bandwidth (`harness/roofline.py`).

The other metrics come from the latency pass. An **arrival** is a moment at which output reaches
the client, and it may bring several tokens.

| metric | definition | one sample per |
|---|---|---|
| TTFT, time to first token | first arrival - request sent | request |
| ITL, inter-token latency | gap between two consecutive arrivals | gap |
| TPOT | (last arrival - first arrival) / (N - 1) | request |
| E2E, end-to-end latency | response complete - request sent | request |
| tokens/s per sequence | 1 / TPOT | request |
| batch throughput | B · N / wall time of the batch, prefill included | batch |
| total throughput | (input tokens + B · N) / wall time of the batch | batch |
| requests/s | B / wall time of the batch | batch |
| tokens per arrival | N / number of arrivals, mean over the requests | batch size |
| peak GPU memory | most memory in use on the GPU, sampled during warmup | batch size |

## Rules

1. **No samples means `None`**, shown as "—". Never 0 and never NaN. A request with one output
   token has a TTFT but no ITL or TPOT. So has a request whose tokens all came in one arrival.
2. **ITL is not divided by the tokens of an arrival.** It is the pause that a reader sees. If an
   engine sends k tokens at a time, its ITL is k times its TPOT, and "tokens per arrival" shows k.
   Compare the ITL of two engines only if that is about 1 for both. TPOT stays comparable: a first
   arrival of k tokens makes it too small by only (k - 1) / (N - 1).
3. **Output that arrives within 0.1 ms is one arrival.** The network stack split it; no decode step
   is that short. Without this rule the ITL would contain many gaps of almost zero.
4. **An event without text is not an arrival.** A server may hold a token back until its UTF-8
   sequence is complete. The number of tokens is the one that the server reports at the end.
5. **A request fails** if it returns an error, breaks off, or does not have exactly N tokens.
   Failures are counted and reported with their reasons. Their whole batch is left out of the
   latency metrics, because the other requests then ran in a smaller batch. In the differential
   pass a failure ends the engine's run, and the batch sizes measured before it are kept.
6. **A percentile needs at least one sample beyond it**: 10 samples for p90, 20 for p95, 100 for p99.
   Otherwise it is `None`. The standard deviation needs two samples. Percentiles always count from
   the smallest value, also for throughput, whose slow tail is therefore near `min`.
7. **Requests of one batch are not independent.** They share their decode steps, so 80 requests in
   5 batches say less about the variation between runs than 80 separate runs would.
8. **Reports derive from raw samples.** Result files hold no metric, so `cli.py report` reproduces
   the tables, and an old run can be read with new definitions.

## What is not comparable

**The TTFT of Obelisk and MPK is another quantity**, and with it their E2E latency, batch
throughput, total throughput and requests/s. Tables mark these engines and say why. The
differential TPOT, ITL and TPOT are comparable.

- *Obelisk* has no prefill graph. It feeds the prompt token by token, so its TTFT is the time of
  `prompt_len` decode steps, where other engines process the prompt in one pass.
- *MPK* is timed with one-token prompts and decodes the rest of the prompt length as output
  (`harness/engines/mpk.py` says why), so its TTFT also contains `prompt_len` decode steps.

**Engines that do not stream** (MPK, whose whole decode loop runs on the GPU) have no arrivals. Their
TTFT is T(1), the time of a request for one token, and their E2E latency is T(N), both from the
differential pass. The same holds for results recorded before the latency pass existed. The tables
mark such a TTFT. It also contains the end of the request, so it is an upper bound.

**Peak GPU memory** says what an engine reserves, not what the model needs. vLLM and SGLang, for
example, claim most of the GPU at start and manage it themselves.

In-process engines (transformers, Obelisk) note an arrival when the tokens of a step are on the host.
The latencies of servers include HTTP on the local machine.

## Not measured yet

**Goodput**, the rate of requests that meet latency targets, only makes sense when requests arrive on
their own schedule and may have to queue (an open-loop benchmark). Obelisk cannot run one: its batch
is fixed when the megakernel is compiled, and it has no scheduler that admits requests. With closed
batches nothing queues, and goodput would only restate TTFT and TPOT. It needs a prefill graph and a
scheduler first.
