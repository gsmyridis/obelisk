"""The decode loop that both libraries of MLX models are benchmarked with."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from .protocol import Decoded


class MlxDecoder:
    """A model in MLX, with the cache that its library makes for it.

    Steps overlap as in `mlx_lm.generate`: the GPU gets the next one before the host reads the last.
    """

    def __init__(
        self,
        logits: Callable[[mx.array, Any], mx.array],
        make_cache: Callable[[], Any],
        description: dict[str, Any],
    ) -> None:
        self._logits = logits
        self._make_cache = make_cache
        self._description = description
        # As the libraries do: memory that is wired is not paged out between steps.
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

    def describe(self) -> dict[str, Any]:
        return self._description

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        started = time.perf_counter()
        cache = self._make_cache()

        def step(tokens: mx.array) -> mx.array:
            following = mx.argmax(self._logits(tokens, cache)[:, -1], axis=-1)
            mx.async_eval(following)
            return following

        tokens, arrivals = [], []
        following = step(mx.array(prompts))
        for i in range(new_tokens):
            current = following
            if i + 1 < new_tokens:
                following = step(current[:, None])
            tokens.append(current.tolist())
            arrivals.append(time.perf_counter() - started)
        return Decoded([list(t) for t in zip(*tokens, strict=True)], arrivals)

    def predict(self, sequences: list[list[int]]) -> list[list[int]]:
        """The most likely token after every position of each sequence."""
        return mx.argmax(self._logits(mx.array(sequences), None), axis=-1).tolist()
