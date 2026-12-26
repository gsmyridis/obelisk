"""Reference tokens from HuggingFace, and the check that an engine reproduces them.

    python -m harness.reference_tokens MODEL      (in the venv of a huggingface engine)

A fast wrong answer is not a result, so a compiler under test must first generate the same
text as eager PyTorch. Bit-equality is too strict: kernels sum in different orders, so where
the two best logits nearly tie, either token is right. After such a tie the texts differ and
say nothing more, so each sequence is compared up to its first difference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config import BENCH_DIR, slug

BATCH = 16
PROMPT_LEN = 32
NEW_TOKENS = 64
TOP = 5

TEXT = """\
A graphics processor spends most of its energy moving data. Reading one number from memory
costs hundreds of times more than multiplying it, so fast programs are arranged around the
memory hierarchy: registers at the top, then shared memory, the second level cache, and the
stacks of memory next to the chip. A matrix product is cut into tiles that fit in shared
memory. While one tile is being multiplied, the next one is already on its way, and the
result of the previous one is being written back. Language models produce text one token at
a time. For every token the processor reads all the weights of the model once, together with
the keys and values of the tokens that came before. When only a few sequences are generated
at once, the weights dominate, and the speed of the memory sets a limit that no amount of
arithmetic can beat. The history of computing is full of such limits, and of people who
found a way around them. In 1965 Gordon Moore predicted that the number of transistors on a
chip would double every year, and later corrected it to every two years. The capital of
France is Paris, the capital of Japan is Tokyo, and the capital of Greece is Athens."""


def reference_path(model: str) -> Path:
    """Where the reference tokens of a model are kept on the GPU machine."""
    return BENCH_DIR / "reference" / f"{slug(model)}.json"


def generate(model: str) -> dict:
    """Decodes the reference prompts with eager HuggingFace on the GPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = AutoTokenizer.from_pretrained(model).encode(TEXT, add_special_tokens=False)
    stride = (len(ids) - PROMPT_LEN) // (BATCH - 1)
    if stride < 1:
        raise SystemExit("TEXT is too short for the reference prompts")
    prompts = [ids[i * stride : i * stride + PROMPT_LEN] for i in range(BATCH)]

    lm = AutoModelForCausalLM.from_pretrained(
        model, dtype="bfloat16", device_map="cuda"
    ).eval()
    return {"model": model, **greedy(lm, prompts, NEW_TOKENS)}


def greedy(lm: Any, prompts: list[list[int]], new_tokens: int) -> dict:
    """Decodes with a HuggingFace model, keeping the best logits of every step."""
    import torch

    tokens: list[list[int]] = [[] for _ in prompts]
    top: list[list[dict]] = [[] for _ in prompts]
    with torch.inference_mode():
        step, cache = torch.tensor(prompts, device=lm.device), None
        for _ in range(new_tokens):
            out = lm(input_ids=step, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            best = out.logits[:, -1].float().topk(TOP)
            step = best.indices[:, :1]
            for b in range(len(prompts)):
                tokens[b].append(int(step[b, 0]))
                top[b].append(
                    {
                        str(int(i)): float(v)
                        for i, v in zip(best.indices[b], best.values[b], strict=True)
                    }
                )
    return {"prompts": prompts, "tokens": tokens, "top_logits": top}


def check(reference: dict, got: list[list[int]], margin: float) -> dict:
    """Compares generated tokens with the reference.

    Raises:
        RuntimeError: If a sequence first differs at a token whose logit in the reference is
            more than `margin` below the best one.
    """
    matched = []
    for b, tokens in enumerate(got):
        want = reference["tokens"][b]
        at = next(
            (i for i, (x, y) in enumerate(zip(tokens, want, strict=True)) if x != y),
            None,
        )
        matched.append(len(want) if at is None else at)
        if at is None:
            continue
        top = reference["top_logits"][b][at]
        best = top[str(want[at])]
        gap = best - top[str(tokens[at])] if str(tokens[at]) in top else None
        if gap is None or gap > margin:
            where = (
                f"outside the top {TOP}"
                if gap is None
                else f"{gap:.2f} below the best logit"
            )
            raise RuntimeError(
                f"wrong output: sequence {b} matches HuggingFace for {at} tokens, then gives token "
                f"{tokens[at]} instead of {want[at]} "
                f"({where}; near-ties up to {margin} are allowed)"
            )
    return {
        "sequences": len(matched),
        "tokens_compared": sum(matched),
        "min_prefix": min(matched),
    }


def main() -> None:
    """Writes the reference tokens of the model named on the command line."""
    model = sys.argv[1]
    out = reference_path(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(generate(model)))
    print(f"reference tokens of {model}: {out}", flush=True)


if __name__ == "__main__":
    main()
