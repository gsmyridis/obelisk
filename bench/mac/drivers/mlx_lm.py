"""MLX, with the model and the KV cache of `mlx_lm`.

python -m mac.drivers.mlx_lm --model NAME --snapshot DIR --batch B --max-len N
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from .mlx_decoder import MlxDecoder
from .protocol import arguments, serve


def load(snapshot: Path) -> MlxDecoder:
    """Returns the model of a checkpoint that `mlx_lm` knows."""
    model, config = load_model(snapshot)
    mx.eval(model.parameters())
    quantization = config.get("quantization")
    return MlxDecoder(
        lambda tokens, cache: model(tokens, cache=cache),
        lambda: make_prompt_cache(model),
        {
            "version": f"mlx {version('mlx')}, mlx-lm {version('mlx-lm')}",
            "quantization": quantization
            and {k: v for k, v in quantization.items() if not isinstance(v, dict)},
        },
    )


if __name__ == "__main__":
    serve(load(arguments().parse_args().snapshot))
