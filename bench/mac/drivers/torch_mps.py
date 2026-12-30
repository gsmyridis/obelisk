"""PyTorch on MPS, with the model of `transformers`, eager or compiled.

python -m mac.drivers.torch_mps --model NAME --snapshot DIR --batch B --max-len N [--compile]
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache

from .protocol import Decoded, arguments, serve


class TorchDecoder:
    """A `transformers` model. Compiled, it has a cache of fixed size, so that no shape changes."""

    def __init__(self, snapshot: Path, max_len: int, *, compiled: bool) -> None:
        self._lm = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=torch.bfloat16, device_map="mps", use_kernels=False
        ).eval()
        self._max_len = max_len
        self._compiled = compiled
        self._step = torch.compile(self._lm.forward) if compiled else self._lm.forward

    def describe(self) -> dict[str, Any]:
        return {
            "version": f"torch {torch.__version__}, transformers {transformers.__version__}",
            "compiled": self._compiled,
        }

    @torch.inference_mode()
    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        started = time.perf_counter()
        config = self._lm.config
        cache = (
            StaticCache(config=config, max_cache_len=self._max_len)
            if self._compiled
            else DynamicCache(config=config)
        )
        read, forward = torch.tensor(prompts, device="mps"), self._lm.forward
        position = torch.arange(read.shape[1], device="mps")[None]
        tokens, arrivals = [], []
        for _ in range(new_tokens):
            logits = forward(
                input_ids=read,
                past_key_values=cache,
                position_ids=position,
                use_cache=True,
                logits_to_keep=1,
            ).logits
            read = logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(read[:, 0].tolist())
            arrivals.append(time.perf_counter() - started)
            position, forward = position[:, -1:] + 1, self._step
        return Decoded([list(t) for t in zip(*tokens, strict=True)], arrivals)

    @torch.inference_mode()
    def predict(self, sequences: list[list[int]]) -> list[list[int]]:
        """The most likely token after every position of each sequence."""
        ids = torch.tensor(sequences, device="mps")
        return self._lm(input_ids=ids, use_cache=False).logits.argmax(-1).tolist()


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    serve(TorchDecoder(args.snapshot, args.max_len, compiled=args.compile))
