"""HuggingFace transformers in-process: the "PyTorch" baselines.

compile=False: eager PyTorch, dynamic KV cache. One kernel launch per op, Python
               dispatch every step — the floor.
compile=True:  the documented transformers recipe — static KV cache (fixed shapes) +
               torch.compile(mode="reduce-overhead", fullgraph=True), which fuses
               elementwise ops with Inductor and replays each step as a CUDA graph.

Note that HF `generate()` still runs Python per step (logits processors, stopping
criteria), so this is "torch.compile as most users get it", not gpt-fast's hand-trimmed
loop. A static cache is re-created when batch size or max length grows; the warmup
repetitions absorb those recompiles.
"""

from __future__ import annotations

import time

from ..protocol import GenResult


class HFTorch:
    def __init__(self, *, model: str, compile: bool):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.compile = compile
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        self.vocab_size = self.model.get_input_embeddings().num_embeddings
        if compile:
            # Distinct shapes: prefill vs decode, x batch sizes, x the two cache lengths.
            torch._dynamo.config.cache_size_limit = 64
            self.model.generation_config.cache_implementation = "static"
            self.model.forward = torch.compile(self.model.forward, mode="reduce-overhead", fullgraph=True)

    def describe(self) -> dict:
        return {"compile": self.compile, "cache": "static" if self.compile else "dynamic"}

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        torch = self.torch
        ids = torch.tensor(prompts, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,  # masks EOS until new_tokens are out
                do_sample=False,
                pad_token_id=0,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        got = out.shape[1] - ids.shape[1]
        if got != new_tokens:
            raise RuntimeError(f"asked for {new_tokens} tokens, generate() returned {got}")
        return GenResult(elapsed, [ids.shape[1]] * len(prompts))
