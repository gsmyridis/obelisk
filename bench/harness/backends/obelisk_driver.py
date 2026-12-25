"""Serves decode requests with one megakernel, for `obelisk.py`:

    python -m harness.backends.obelisk_driver ARTIFACT_DIR WEIGHTS_DIR megakernel|separate

Reads one request per line from stdin: the number of new tokens, then the prompts, one
sequence after another. Answers with a line `tokens ...` in the same order.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model


class Weights(Mapping[str, np.ndarray]):
    """The arrays that `obelisk_weights.convert` wrote, each read when it is asked for."""

    def __init__(self, directory: Path):
        self._paths = {path.stem: path for path in directory.glob("*.npy")}

    def __getitem__(self, name: str) -> np.ndarray:
        return np.load(self._paths[name], mmap_mode="r")

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)


def generate(model: Model, prompts: np.ndarray, new_tokens: int) -> np.ndarray:
    """Greedy decode. `prompts` is `[batch, length]`, the result `[batch, new_tokens]`."""
    batch, prompt_len = prompts.shape
    generated = np.empty((batch, new_tokens), np.int32)
    # The graph decodes one position per run, so the prompt is fed token by token.
    tokens = prompts[:, 0]
    for pos in range(prompt_len + new_tokens - 1):
        (tokens,) = model.execute(tokens, np.full(batch, pos, np.int32))
        if pos + 1 < prompt_len:
            tokens = prompts[:, pos + 1]
        else:
            generated[:, pos + 1 - prompt_len] = tokens
    return generated


def main(artifact: str, weights: str, launch: str) -> None:
    session = InferenceSession()
    compiled = session.compile(EmittedMojo.load(artifact))
    model = session.init(
        compiled,
        weights_registry=Weights(Path(weights)),
        separate_kernels=launch == "separate",
    )
    (batch,) = model.inputs[0].shape
    print("ready", flush=True)
    for line in sys.stdin:
        new_tokens, *prompts = map(int, line.split())
        request = np.array(prompts, np.int32).reshape(batch, -1)
        print("tokens", *generate(model, request, new_tokens).ravel(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
