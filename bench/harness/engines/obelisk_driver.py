"""Serves decode requests with one megakernel, for `obelisk.py`.

    python -m harness.engines.obelisk_driver ARTIFACT_DIR WEIGHTS_DIR megakernel|separate

Reads one request per line from stdin: the number of new tokens, the length of each prompt, then the
prompts, one after another. Answers with a line `tokens ...` that has the new tokens of one sequence
after another. Three more requests:

- `times` is answered with a line `times ...`: when each token of the previous request was ready on
  the host, in seconds after that request was read. It is separate, so that timed requests do not
  pay for printing it.
- `predict`, followed by the lengths of sequences and the sequences, is answered with a line
  `tokens ...` that has the next token after every position of every sequence.
- `timeline PATH` is answered with a line `timeline`, after writing that of the last decode step
  to PATH. The megakernel must have been emitted with `profile`.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model, Output, Run

from .obelisk_weights import ConvertedWeights


@dataclass(frozen=True)
class AlignedSequences:
    """The sequences of a batch, arranged so that all of them end in the same step.

    The graph reads one token per sequence and run. A shorter sequence begins later, and until then
    it reads its first token at position 0 again, which leaves the same entry in its KV cache.
    """

    tokens: np.ndarray
    """What each sequence reads in each step, `[batch, steps]`."""
    delays: np.ndarray
    """The step in which each sequence begins, `[batch]`."""

    @classmethod
    def of(cls, sequences: list[np.ndarray]) -> AlignedSequences:
        lengths = np.array([len(s) for s in sequences])
        delays = lengths.max() - lengths
        padded = [
            np.pad(s, (delay, 0), mode="edge")
            for s, delay in zip(sequences, delays, strict=True)
        ]
        return cls(np.stack(padded), delays)

    def positions(self, step: int) -> np.ndarray:
        """The position of each sequence in a step, which may be after the last of `tokens`."""
        return np.maximum(step - self.delays, 0).astype(np.int32)


def greedy_decode(
    model: Model, prompts: AlignedSequences, new_tokens: int
) -> tuple[np.ndarray, list[float]]:
    """Decodes the prompts to `[batch, new_tokens]`, and says when each step was done."""
    batch, prompt_steps = prompts.tokens.shape
    generated = np.empty((batch, new_tokens), np.int32)
    done_at = []

    def start(step: int, tokens: np.ndarray | Output) -> Run:
        return model.start(tokens, prompts.positions(step))

    # The graph decodes one position per run, so the prompt is fed token by token.
    run = start(0, prompts.tokens[:, 0])
    for step in range(1, prompt_steps + new_tokens):
        # Every step is started before the host has the token of the one before.
        following = None
        if step < prompt_steps:
            following = start(step, prompts.tokens[:, step])
        elif step < prompt_steps + new_tokens - 1:
            following = start(step, run.outputs[0])
        (tokens,) = run.wait()
        if step >= prompt_steps:
            generated[:, step - prompt_steps] = tokens
            done_at.append(time.perf_counter())
        if following is not None:
            run = following
    return generated, done_at


def predict(model: Model, sequences: AlignedSequences) -> list[np.ndarray]:
    """The most likely next token after every position of each sequence."""
    predicted = np.empty_like(sequences.tokens)
    for step in range(predicted.shape[1]):
        (predicted[:, step],) = model.execute(
            sequences.tokens[:, step], sequences.positions(step)
        )
    return [row[delay:] for row, delay in zip(predicted, sequences.delays, strict=True)]


def read_sequences(words: list[str], batch: int) -> AlignedSequences:
    """Reads the lengths of the sequences of a batch, and then their tokens."""
    numbers = np.array(words, np.int32)
    lengths, tokens = numbers[:batch], numbers[batch:]
    if lengths.sum() != len(tokens):
        raise ValueError(f"the lengths add up to {lengths.sum()}, not {len(tokens)}")
    return AlignedSequences.of(np.split(tokens, np.cumsum(lengths)[:-1]))


def main(artifact: str, weights: str, launch: str) -> None:
    """Loads the megakernel and answers requests until stdin closes."""
    session = InferenceSession()
    model = session.init(
        session.compile(EmittedMojo.load(artifact)),
        weights_registry=ConvertedWeights(Path(weights)),
        separate_kernels=launch == "separate",
    )
    # Stdout is for answers. The log of the engine gets this.
    for kernel in model.kernels():
        print(kernel, file=sys.stderr, flush=True)
    (batch,) = model.inputs[0].shape
    times: list[float] = []
    print("ready", flush=True)
    for line in sys.stdin:
        if line.strip() == "times":
            print("times", *(f"{t:.6f}" for t in times), flush=True)
            continue
        if line.startswith("timeline "):
            model.timeline().save(line.removeprefix("timeline ").strip())
            print("timeline", flush=True)
            continue
        if line.startswith("predict "):
            given = read_sequences(line.split()[1:], batch)
            print("tokens", *np.concatenate(predict(model, given)), flush=True)
            continue
        started = time.perf_counter()
        new_tokens, *prompts = line.split()
        generated, done_at = greedy_decode(
            model, read_sequences(prompts, batch), int(new_tokens)
        )
        print("tokens", *generated.ravel(), flush=True)
        times = [t - started for t in done_at]


if __name__ == "__main__":
    main(*sys.argv[1:])
