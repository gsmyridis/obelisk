"""MLX, with the model and the KV cache of `mlx_lm`.

    python -m mac.drivers.mlx_lm --model NAME --snapshot DIR --batch B --max-len N

Steps overlap as in `mlx_lm.generate`: the GPU gets the next one before the host reads the last.
"""

from __future__ import annotations

import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from .protocol import Decoded, arguments, serve


class MlxDecoder:
    """An `mlx_lm` model."""

    def __init__(self, snapshot: Path) -> None:
        self._model, self._config = load_model(snapshot)
        mx.eval(self._model.parameters())
        # As `mlx_lm` does: memory that is wired is not paged out between steps.
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

    def describe(self) -> dict[str, Any]:
        quantization = self._config.get("quantization")
        return {
            "version": f"mlx {version('mlx')}, mlx-lm {version('mlx-lm')}",
            "quantization": quantization
            and {k: v for k, v in quantization.items() if not isinstance(v, dict)},
        }

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        started = time.perf_counter()
        cache = make_prompt_cache(self._model)

        def step(tokens: mx.array) -> mx.array:
            following = mx.argmax(self._model(tokens, cache=cache)[:, -1], axis=-1)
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
        return mx.argmax(self._model(mx.array(sequences)), axis=-1).tolist()


if __name__ == "__main__":
    serve(MlxDecoder(arguments().parse_args().snapshot))
