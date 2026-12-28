"""Serves decode requests with one megakernel, for `obelisk.py`.

    python -m harness.engines.obelisk_driver ARTIFACT_DIR WEIGHTS_DIR megakernel|separate

Reads one request per line from stdin: the number of new tokens, then the prompts, one sequence
after another. Answers with a line `tokens ...` in the same order. Three more requests:

- `times` is answered with a line `times ...`: when each token of the previous request was ready on
  the host, in seconds after that request was read. It is separate, so that timed requests do not
  pay for printing it.
- `predict`, followed by sequences instead of prompts, is answered with a line `tokens ...` that has
  the next token after every position of every sequence.
- `timeline PATH` is answered with a line `timeline`, after writing that of the last decode step
  to PATH. The megakernel must have been emitted with `profile`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model, Output, Run

from .obelisk_weights import ConvertedWeights


def greedy_decode(
    model: Model, prompts: np.ndarray, new_tokens: int
) -> tuple[np.ndarray, list[float]]:
    """Decodes `prompts [batch, length]` to `[batch, new_tokens]`, and when each step was done."""
    batch, prompt_len = prompts.shape
    generated = np.empty((batch, new_tokens), np.int32)
    done_at = []

    def start(pos: int, tokens: np.ndarray | Output) -> Run:
        return model.start(tokens, np.full(batch, pos, np.int32))

    # The graph decodes one position per run, so the prompt is fed token by token.
    run = start(0, prompts[:, 0])
    for pos in range(1, prompt_len + new_tokens):
        # Every step is started before the host has the token of the one before.
        following = None
        if pos < prompt_len:
            following = start(pos, prompts[:, pos])
        elif pos < prompt_len + new_tokens - 1:
            following = start(pos, run.outputs[0])
        (tokens,) = run.wait()
        if pos >= prompt_len:
            generated[:, pos - prompt_len] = tokens
            done_at.append(time.perf_counter())
        if following is not None:
            run = following
    return generated, done_at


def predict(model: Model, sequences: np.ndarray) -> np.ndarray:
    """The most likely next token after every position of `sequences [batch, length]`."""
    batch, length = sequences.shape
    predicted = np.empty((batch, length), np.int32)
    for pos in range(length):
        (predicted[:, pos],) = model.execute(
            sequences[:, pos], np.full(batch, pos, np.int32)
        )
    return predicted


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
            given = np.array(line.split()[1:], np.int32).reshape(batch, -1)
            print("tokens", *predict(model, given).ravel(), flush=True)
            continue
        started = time.perf_counter()
        new_tokens, *prompts = map(int, line.split())
        request = np.array(prompts, np.int32).reshape(batch, -1)
        generated, done_at = greedy_decode(model, request, new_tokens)
        print("tokens", *generated.ravel(), flush=True)
        times = [t - started for t in done_at]


if __name__ == "__main__":
    main(*sys.argv[1:])
