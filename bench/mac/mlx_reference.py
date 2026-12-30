"""Reference tokens of checkpoints that MLX quantized, which HuggingFace cannot load.

    envs/mlx/bin/python -m mac.mlx_reference MODEL LENGTH

It writes what `harness.reference_tokens` does. The quantized weights are the checkpoint's, but
every other number is `f32`, so this is more exact than any engine that is compared with it.
"""

from __future__ import annotations

import json
import sys

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load

from harness.reference_tokens import (
    BATCH,
    NEW_TOKENS,
    PROMPT_LEN,
    TEXT,
    TOP,
    reference_path,
)


def decode(
    model: nn.Module, prompts: list[list[int]], length: int, *, sampled: bool
) -> tuple[list[list[int]], list[list[dict[str, float]]]]:
    """As `harness.reference_tokens.decode`."""
    cache = make_prompt_cache(model)
    sequences = [list(p) for p in prompts]
    top: list[list[dict[str, float]]] = [[] for _ in prompts]
    step = mx.array(prompts)
    while True:
        logits = model(step, cache=cache).astype(mx.float32)
        ids = mx.argsort(-logits, axis=-1)[..., :TOP]
        values = mx.take_along_axis(logits, ids, axis=-1)
        for b, (row_ids, row_values) in enumerate(
            zip(ids.tolist(), values.tolist(), strict=True)
        ):
            for i, v in zip(row_ids, row_values, strict=True):
                top[b].append({str(t): x for t, x in zip(i, v, strict=True)})
        if len(sequences[0]) == length:
            return sequences, top
        last = logits[:, -1]
        following = mx.random.categorical(last) if sampled else ids[:, -1, 0]
        for sequence, token in zip(sequences, following.tolist(), strict=True):
            sequence.append(token)
        step = following[:, None]


def main() -> None:
    """Writes the reference tokens of the model named on the command line."""
    name, length = sys.argv[1], int(sys.argv[2])
    model, tokenizer = load(snapshot_download(name, local_files_only=True))
    model.set_dtype(mx.float32)
    mx.random.seed(0)
    ids = tokenizer.encode(TEXT, add_special_tokens=False)
    stride = (len(ids) - PROMPT_LEN) // (BATCH - 1)
    prompts = [ids[i * stride : i * stride + PROMPT_LEN] for i in range(BATCH)]
    greedy, top = decode(model, prompts, PROMPT_LEN + NEW_TOKENS, sampled=False)
    sequences, sequences_top = decode(model, prompts, length, sampled=True)
    out = reference_path(name)
    out.write_text(
        json.dumps(
            {
                "model": name,
                "prompts": prompts,
                "tokens": [sequence[PROMPT_LEN:] for sequence in greedy],
                "top_logits": [logits[PROMPT_LEN - 1 : -1] for logits in top],
                "sequences": sequences,
                "sequences_top_logits": sequences_top,
            }
        )
    )
    print(f"reference tokens of {name}: {out}", flush=True)


if __name__ == "__main__":
    main()
