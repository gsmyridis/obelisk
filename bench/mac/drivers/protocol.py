"""What `mac.run` and an engine say to each other, a line of JSON at a time.

The driver of an engine loads one model for one batch size, prints `ready` and a description of
itself, and then answers requests from stdin:

    {"decode": [[token, ...], ...], "new_tokens": n}
        `answer {"tokens": [[token, ...], ...], "arrivals_s": [...], "gpu_s": [...]}`:
        n greedy tokens for each prompt, when the host had those of each step, counted from the
        request, and how long the GPU took for each step, if the engine can tell. An engine that
        cannot tell the steps apart gives only the first and the last arrival.
    {"predict": [[token, ...], ...]}
        `answer {"tokens": [[token, ...], ...]}`: the most likely token after every position.

Only an engine that lets a caller feed it a given sequence answers `predict`, and its description
says `"predicts": true`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Decoded:
    """What an engine generated, and when."""

    tokens: list[list[int]]
    arrivals_s: list[float]
    gpu_s: list[float] = field(default_factory=list)


class Decoder(Protocol):
    """A loaded model."""

    def describe(self) -> dict[str, Any]:
        """Versions and settings, to record with the results."""

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        """Generates exactly `new_tokens` greedy tokens for each prompt, as one batch."""


def arguments() -> argparse.ArgumentParser:
    """The arguments that every driver gets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="its name on HuggingFace")
    parser.add_argument("--snapshot", type=Path, required=True, help="the checkpoint")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--max-len", type=int, required=True)
    return parser


def serve(decoder: Decoder) -> None:
    """Answers requests until stdin closes."""
    # Libraries print to stdout. Answers begin with a word that `mac.run` waits for.
    description = decoder.describe() | {"predicts": hasattr(decoder, "predict")}
    print("ready", json.dumps(description), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if "predict" in request:
            answer = {"tokens": decoder.predict(request["predict"])}  # type: ignore[attr-defined]
        else:
            decoded = decoder.decode(request["decode"], request["new_tokens"])
            answer = {
                "tokens": decoded.tokens,
                "arrivals_s": decoded.arrivals_s,
                "gpu_s": decoded.gpu_s,
            }
        print("answer", json.dumps(answer), flush=True)
