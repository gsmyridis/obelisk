"""Reference tokens from HuggingFace, and the check that an engine reproduces them.

    python -m harness.reference_tokens MODEL LENGTH      (in the venv of a huggingface engine)

A fast wrong answer is not a result, so a compiler under test must first agree with eager PyTorch.
Bit-equality is too strict: kernels sum in different orders, so where the two best logits nearly
tie, either token is right. There are two checks, because not every engine can do the better one:

- `check_predictions` feeds the engine a given sequence and compares the token that it predicts at
  every position. A near-tie has no consequences, so every position of a long sequence counts, and
  so do the entries of the KV cache that only long sequences reach.
- `check_generated` lets the engine generate freely. After a near-tie the texts differ and say
  nothing more, so each sequence is compared up to its first difference.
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
"""What `check_generated` compares at most."""
TOP = 5

FAR = 2.0
"""A predicted token whose logit is this far below the best one is wrong by itself. An estimate:
16 steps of bf16 at logits of 16 to 32, which rounding should not reach."""
MAX_OUTLIERS = 0.005
"""The share of positions that may miss the margin without being far off. Tens of thousands of
positions are compared, so rounding exceeds any useful margin at some of them. An estimate too: a
result records the share that was found, from which it can be set."""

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


def generate(model: str, length: int) -> dict:
    """Decodes the reference prompts with eager HuggingFace on the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = AutoTokenizer.from_pretrained(model).encode(TEXT, add_special_tokens=False)
    stride = (len(ids) - PROMPT_LEN) // (BATCH - 1)
    if stride < 1:
        raise SystemExit("TEXT is too short for the reference prompts")
    prompts = [ids[i * stride : i * stride + PROMPT_LEN] for i in range(BATCH)]

    # By default transformers replaces layers by kernels that it downloads, in whatever version is
    # the newest. The reference is transformers' own code, and nothing can be downloaded here.
    lm = AutoModelForCausalLM.from_pretrained(
        model, dtype="bfloat16", device_map="cuda", use_kernels=False
    ).eval()
    greedy, top = decode(lm, prompts, PROMPT_LEN + NEW_TOKENS)
    # Sampled, because greedy text soon repeats itself. The next token of a repetition can be
    # guessed from few of the entries in the KV cache, so wrong entries could go unnoticed.
    sampler = torch.Generator(lm.device).manual_seed(0)
    sequences, sequences_top = decode(lm, prompts, length, sampler)
    return {
        "model": model,
        "prompts": prompts,
        "tokens": [sequence[PROMPT_LEN:] for sequence in greedy],
        "top_logits": [logits[PROMPT_LEN - 1 : -1] for logits in top],
        "sequences": sequences,
        "sequences_top_logits": sequences_top,
    }


def decode(
    lm: Any, prompts: list[list[int]], length: int, sampler: Any = None
) -> tuple[list[list[int]], list[list[dict[str, float]]]]:
    """Continues the prompts to `length` tokens with a HuggingFace model.

    Args:
        lm: The model.
        prompts: Prompts of the same length.
        length: The length of the sequences, prompt included.
        sampler: The `torch.Generator` to draw tokens with. Greedy without one.

    Returns:
        The sequences, and for each of their positions the best logits after reading it, by token.
    """
    import torch

    sequences = [list(p) for p in prompts]
    top: list[list[dict[str, float]]] = [[] for _ in prompts]
    with torch.inference_mode():
        step, cache = torch.tensor(prompts, device=lm.device), None
        while True:
            out = lm(input_ids=step, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits.float()
            best = logits.topk(TOP)
            ids, values = best.indices.tolist(), best.values.tolist()
            for b in range(len(prompts)):
                for i, v in zip(ids[b], values[b], strict=True):
                    top[b].append({str(t): x for t, x in zip(i, v, strict=True)})
            if len(sequences[0]) == length:
                return sequences, top
            if sampler is None:
                step = best.indices[:, -1, :1]
            else:
                step = logits[:, -1].softmax(-1).multinomial(1, generator=sampler)
            for sequence, token in zip(sequences, step[:, 0].tolist(), strict=True):
                sequence.append(token)


# =======================================================================
# CHECKS
# =======================================================================


def check_predictions(
    reference: dict, predicted: list[list[int]], margin: float
) -> dict:
    """Compares what an engine predicts after every token of the reference sequences.

    Args:
        reference: What `generate` returned.
        predicted: Per sequence, the token predicted at each position, for as many positions as the
            engine was given.
        margin: The distance from the best logit up to which another token counts as a near-tie.

    Raises:
        RuntimeError: If a prediction is far off, or too many are outside of the margin.
    """
    compared = equal = outliers = 0
    largest = 0.0
    for b, tokens in enumerate(predicted):
        for at, token in enumerate(tokens):
            top = reference["sequences_top_logits"][b][at]
            best = max(top.values())
            # A token that is not among the recorded ones is at least as far away as the last one.
            gap = best - top.get(str(token), min(top.values()))
            if gap > FAR:
                raise RuntimeError(
                    f"wrong output: after {at + 1} tokens of sequence {b} it predicts token "
                    f"{token}, whose logit in HuggingFace is at least {gap:.2f} below the best"
                )
            compared += 1
            equal += str(token) in top and gap == 0
            outliers += gap > margin
            largest = max(largest, gap)
    if outliers > MAX_OUTLIERS * compared:
        raise RuntimeError(
            f"wrong output: {outliers} of {compared} predicted tokens are more than {margin} "
            "below the best logit in HuggingFace, too many for rounding"
        )
    return {
        "sequences": len(predicted),
        "tokens_compared": compared,
        "equal": equal,
        "outliers": outliers,
        "largest_gap": largest,
    }


def check_generated(reference: dict, got: list[list[int]], margin: float) -> dict:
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
    model, length = sys.argv[1], int(sys.argv[2])
    out = reference_path(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(generate(model, length)))
    print(f"reference tokens of {model}: {out}", flush=True)


if __name__ == "__main__":
    main()
