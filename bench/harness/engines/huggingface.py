"""HuggingFace transformers in-process: the "PyTorch" baselines.

compile = false: eager PyTorch with a dynamic KV cache. One kernel launch per op and Python
dispatch in every step: the floor.

compile = true: the documented transformers recipe, a static KV cache (fixed shapes) and a
`CompileConfig`. transformers then runs the decode steps through
torch.compile(mode="reduce-overhead", fullgraph=True), which fuses elementwise ops with Inductor
and replays each step as a CUDA graph. It runs the prompt eagerly.

`generate()` still runs Python per step (logits processors, stopping criteria), so this is
"torch.compile as most users get it", not a hand-trimmed loop. A static cache is created again when
the batch size or the maximum length grows; the warmup repetitions absorb those recompiles.
"""

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, CompileConfig
from transformers.generation.streamers import BaseStreamer

from ..config import HuggingFaceOptions
from ..measure import BatchTiming, Engine, RequestTrace


class HuggingFaceEngine(Engine):
    """A transformers model in this process."""

    def __init__(
        self, options: HuggingFaceOptions, model: str, device: str = "cuda"
    ) -> None:
        self._compile = options.compile
        self._device = torch.device(device)
        # Engines cannot download anything, so also not the kernels that transformers would replace
        # some layers by. Their version could not be pinned either.
        self._model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device, use_kernels=False
        )
        self._model.eval()
        self.vocab_size = self._model.get_input_embeddings().num_embeddings
        if options.compile:
            # Distinct shapes: batch sizes x the two cache lengths.
            torch._dynamo.config.cache_size_limit = 64
            self._model.generation_config.cache_implementation = "static"
            # Not torch.compile(model.forward): that also compiles the prompt, whose CUDA graph
            # would create the KV cache as its output, and the next graph overwrites outputs.
            self._model.generation_config.compile_config = CompileConfig(
                mode="reduce-overhead", fullgraph=True
            )

    def describe(self) -> dict:
        return {
            "compile": self._compile,
            "cache": "static" if self._compile else "dynamic",
        }

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        return self._generate(prompts, new_tokens, None)

    def stream(self, prompts: list[list[int]], new_tokens: int) -> list[RequestTrace]:
        clock = _StepClock()
        timing = self._generate(prompts, new_tokens, clock)
        # The first call hands over the prompts.
        arrivals = [t - clock.started for t in clock.calls[1:]]
        return [
            RequestTrace(0.0, arrivals, timing.elapsed_s, len(p), new_tokens)
            for p in prompts
        ]

    def _generate(
        self, prompts: list[list[int]], new_tokens: int, clock: _StepClock | None
    ) -> BatchTiming:
        ids = torch.tensor(prompts, device=self._device)
        self._synchronize()
        started = time.perf_counter()
        if clock is not None:
            clock.started = started
        with torch.inference_mode():
            out = self._model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,  # masks EOS until new_tokens are out
                do_sample=False,
                pad_token_id=0,
                streamer=clock,
            )
        self._synchronize()
        elapsed = time.perf_counter() - started
        got = out.shape[1] - ids.shape[1]
        if got != new_tokens:
            raise RuntimeError(
                f"asked for {new_tokens} tokens, generate() returned {got}"
            )
        return BatchTiming(elapsed, [ids.shape[1]] * len(prompts))

    def _synchronize(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize()


class _StepClock(BaseStreamer):
    """Notes when `generate()` hands over the tokens of each step, already copied to the host."""

    def __init__(self) -> None:
        self.started = 0.0
        self.calls: list[float] = []

    def put(self, value: torch.Tensor) -> None:
        self.calls.append(time.perf_counter())

    def end(self) -> None:
        pass
