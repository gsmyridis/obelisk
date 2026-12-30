"""MLX, with the language model of a model that `mlx_vlm` has and `mlx_lm` does not.

python -m mac.drivers.mlx_vlm --model NAME[@LOOPS] --snapshot DIR --batch B --max-len N
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from mlx_vlm.utils import load_model

from harness.roofline import split_loops

from .mlx_decoder import MlxDecoder
from .protocol import arguments, serve


def load(snapshot: Path, loops: int | None) -> MlxDecoder:
    """Returns the model of a checkpoint that `mlx_vlm` knows."""
    model = load_model(snapshot)
    if loops is not None:
        # The model reads it at every call, and when it makes a cache.
        model.config.n_recurrent_loops = loops
    language = model.language_model
    return MlxDecoder(
        lambda tokens, cache: language(tokens, cache=cache).logits,
        language.make_cache,
        {"version": f"mlx {version('mlx')}, mlx-vlm {version('mlx-vlm')}"},
    )


if __name__ == "__main__":
    args = arguments().parse_args()
    serve(load(args.snapshot, split_loops(args.model)[1]))
