"""Runs the Llama megakernel of MegaKittens as a server for `megakittens.py`: one JSON request per
line of stdin.

    python megakittens_driver.py CHECKOUT MODEL MAX_LENGTH

It does what `megakernels/scripts/generate.py mode=mk` does: PyTorch reads the prompt, and every
decode step launches the megakernel once, with the embedding and the argmax in PyTorch.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    """Answers requests until stdin closes."""
    checkout, model_name, max_length = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    # The kernel and its loader print to stdout; answers go to a copy that only we have.
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    import torch
    from megakernels.dispatch import make_mk_interpreter, make_schedule_builder
    from megakernels.generators import MK_Generator
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import BatchState, ExtraModelConfig
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    device = "cuda:0"
    torch.cuda.set_device(device)
    with torch.inference_mode():
        model = LlamaForCausalLM.from_pretrained(
            model_name,
            device=device,
            extra_config=ExtraModelConfig(
                interleave_rope=True, max_len_override=max_length, max_batch_size=1
            ),
        )
        schedule = make_schedule_builder("latency").build(model)
        tensorize_instructions(schedule.globs, assign_to_sms("rr", schedule=schedule))
        interpreter = make_mk_interpreter(
            "latency", checkout / "demos" / "low-latency-llama"
        )
        generator = MK_Generator(model, interpreter, schedule)
        print("ready", file=answers)

        for line in sys.stdin:
            request = json.loads(line)
            prompt, new_tokens = request["prompt"], request["new_tokens"]
            if len(prompt) + new_tokens > max_length:
                raise SystemExit(f"the KV cache only holds {max_length} tokens")
            input_ids = torch.tensor([prompt], device=device)
            output = torch.zeros(1, new_tokens, device=device, dtype=torch.long)
            torch.cuda.synchronize()
            start = time.perf_counter()
            prefill = model(
                BatchState(
                    input_ids=input_ids,
                    position_ids=torch.arange(len(prompt), device=device),
                )
            )
            output[:, 0] = prefill.output_ids[:, -1]
            generator.generate(output, len(prompt), new_tokens - 1)
            tokens = output[0].tolist()  # waits for the GPU
            elapsed = time.perf_counter() - start
            answer = {"elapsed_s": elapsed, "tokens": tokens}
            print("result", json.dumps(answer), file=answers)


if __name__ == "__main__":
    main()
