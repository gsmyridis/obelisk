"""Reference tokens of Dory 2.0, which transformers does not have.

    envs/torch/bin/python -m mac.dory2_reference MODEL LENGTH

It writes what `harness.reference_tokens` does. The model is written out from the one that NVIDIA
published for vLLM (https://github.com/vllm-project/vllm/pull/69214), without any of its kernels,
which need CUDA. It computes in `f32`, so it is more exact than the engines that are compared with
it. The number of loops is part of the model's name, see `harness.roofline.split_loops`.
"""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from harness.reference_tokens import (
    BATCH,
    NEW_TOKENS,
    PROMPT_LEN,
    TEXT,
    decode,
    reference_path,
)
from harness.roofline import find_snapshot, split_loops

type Cache = dict[tuple[int, int], Any]
"""What a layer remembers, by its number and the loop."""


class Dory2:
    """The model, called as `harness.reference_tokens.decode` calls one of transformers."""

    def __init__(self, name: str, device: str) -> None:
        snapshot = find_snapshot(name)
        if snapshot is None:
            raise SystemExit(f"no checkpoint of {name}")
        self.snapshot, self.device = snapshot, torch.device(device)
        self.config = SimpleNamespace(
            **json.loads((snapshot / "config.json").read_text())
        )
        self.loops = split_loops(name)[1] or self.config.n_recurrent_loops
        self.weights = {}
        for path in snapshot.glob("*.safetensors"):
            with safe_open(path, "pt") as file:
                for key in file.offset_keys():
                    self.weights[key] = file.get_tensor(key).to(device, torch.float32)

    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: Cache | None, use_cache: bool
    ) -> SimpleNamespace:
        """Reads the next tokens `[batch, length]` of each sequence."""
        config, cache = self.config, past_key_values or {}
        x = self.weights["model.embed_tokens.weight"][input_ids]
        end = config.n_input_layers + config.n_recurrent_layers
        for i in range(config.n_input_layers):
            x = self.layer(i, x, None, cache, 0)
        first = state = x
        for loop in range(self.loops):
            c = self.condition((loop + 1) / self.loops)
            begin = state + first
            x = begin
            if loop > 0:
                seam = "model.loop_seam"
                x = (1 + self.linear(f"{seam}.entry_gamma", c)) * self.norm(
                    f"{seam}.entry_norm", begin
                )
                x = x + self.linear(f"{seam}.entry_beta", c)
                x = x + self.linear(f"{seam}.input_mix", c) * first
            for i in range(config.n_input_layers, end):
                x = self.layer(i, x, c, cache, loop)
            beta = self.linear("model.state_update.proj", begin).sigmoid()
            beta = beta * F.softplus(self.weights["model.state_update.base_alpha_raw"])
            new = state + beta * (x - state)
            gate = float(loop == 0) + self.linear("model.loop_seam.exit_gate", c)
            state = state + gate * (new - state)
        x = state
        for i in range(end, config.num_hidden_layers):
            x = self.layer(i, x, self.condition(1.0), cache, 0)
        logits = self.linear("lm_head", self.norm("model.norm_f", x))
        return SimpleNamespace(logits=logits, past_key_values=cache)

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            x, self.weights[f"{name}.weight"], self.weights.get(f"{name}.bias")
        )

    def norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x, x.shape[-1:], self.weights[f"{name}.weight"], self.config.rms_norm_eps
        )

    def condition(self, progress: float) -> torch.Tensor:
        """The vector that tells a layer how far the loops are, and how many there are."""
        half = self.config.loop_conditioning_hidden_size // 2
        frequencies = torch.exp(-math.log(100.0) * torch.arange(half) / half) * 100.0
        parts = []
        for value in (progress, self.loops / self.config.loop_conditioning_max_loops):
            parts += [torch.cos(value * frequencies), torch.sin(value * frequencies)]
        x = self.linear(
            "model.loop_conditioner.mlp.0", torch.cat(parts).to(self.device)
        )
        return self.linear("model.loop_conditioner.mlp.2", F.silu(x))

    def layer(
        self, i: int, x: torch.Tensor, c: torch.Tensor | None, cache: Cache, loop: int
    ) -> torch.Tensor:
        name = f"model.layers.{i}"
        y = self.norm(f"{name}.norm", x)
        if c is not None:
            of_loop = f"{name}.loop_conditioning"
            y = (1 + self.linear(f"{of_loop}.gamma_head", c)) * y
            y = y + self.linear(f"{of_loop}.beta_head", c)
            inner = self.linear(f"{of_loop}.down_proj", y)
            inner = self.linear(f"{of_loop}.adapter_gate", c) * inner
            y = y + self.linear(f"{of_loop}.up_proj", inner)
        kind = self.config.layer_types[i]
        if kind == "mlp":
            y = F.relu(self.linear(f"{name}.mixer.up_proj", y)).square()
            y = self.linear(f"{name}.mixer.down_proj", y)
        else:
            mix = self.attention if kind == "full_attention" else self.recurrence
            y, cache[i, loop] = mix(f"{name}.mixer", y, cache.get((i, loop)))
        if c is not None:
            y = (1 + self.linear(f"{name}.loop_conditioning.gate_head", c)) * y
        return x + y

    def attention(
        self, name: str, x: torch.Tensor, past: Any
    ) -> tuple[torch.Tensor, Any]:
        q, k, v = (
            self.linear(f"{name}.{part}_proj", x)
            .unflatten(-1, (-1, self.config.head_dim))
            .transpose(1, 2)
            for part in "qkv"
        )
        shared = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(shared, 1), v.repeat_interleave(shared, 1)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        seen = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=x.device)
        seen = seen.tril(k.shape[2] - q.shape[2])
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.config.head_dim)
        read = scores.masked_fill(~seen, -torch.inf).softmax(-1) @ v
        read = read.transpose(1, 2).flatten(2)
        return self.linear(f"{name}.o_proj", read), (k, v)

    def recurrence(
        self, name: str, x: torch.Tensor, past: Any
    ) -> tuple[torch.Tensor, Any]:
        config = self.config
        updates, kernel = config.linear_num_householder, config.linear_conv_kernel_dim
        heads, value_dim = config.linear_num_value_heads, config.linear_value_head_dim
        groups, key_dim = config.linear_num_key_heads, config.linear_key_head_dim
        v, k, q, b, a, z = (self.linear(f"{name}.{p}_proj", x) for p in "vkqbaz")
        mixed = torch.cat([v, k, q], -1)
        if past is None:
            history = mixed.new_zeros(len(x), kernel - 1, mixed.shape[-1])
            state = mixed.new_zeros(len(x), heads, value_dim, key_dim)
        else:
            history, state = past
        window = torch.cat([history, mixed], 1)
        weight = self.weights[f"{name}.conv1d.weight"]
        mixed = F.conv1d(window.transpose(1, 2), weight, groups=len(weight))
        mixed = F.silu(mixed.transpose(1, 2))
        v, k, q = mixed.split([v.shape[-1], k.shape[-1], q.shape[-1]], -1)

        def unit(keys: torch.Tensor) -> torch.Tensor:
            keys = keys.unflatten(-1, (-1, groups, key_dim))
            keys = keys / (keys.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            return keys.repeat_interleave(heads // groups, 3)

        # [batch, tokens, updates, heads, ...]
        k, q = unit(k), unit(q)[:, :, 0] / math.sqrt(key_dim)
        v = v.unflatten(-1, (updates, heads, value_dim))
        b = b.unflatten(-1, (updates, heads)).sigmoid()
        rate = self.weights[f"{name}.A_log"].exp()
        decay = torch.exp(-rate * F.softplus(a + self.weights[f"{name}.dt_bias"]))
        read = []
        for t in range(x.shape[1]):
            state = state * decay[:, t, :, None, None]
            for m in range(updates):
                key = k[:, t, m, :, :, None]
                change = v[:, t, m, :, :, None] - state @ key
                change = b[:, t, m, :, None, None] * change
                state = state + change @ key.transpose(-1, -2)
            read.append((state @ q[:, t, :, :, None])[..., 0])
        gated = torch.stack(read, 1).flatten(2) * F.silu(z)
        grouped = gated.unflatten(-1, (groups, -1))
        mean = grouped.square().mean(-1, keepdim=True)
        normed = (grouped * (mean + config.rms_norm_eps).rsqrt()).flatten(2)
        normed = normed * self.weights[f"{name}.norm.weight"]
        return self.linear(f"{name}.out_proj", normed), (window[:, 1 - kernel :], state)


def main() -> None:
    """Writes the reference tokens of the model named on the command line."""
    name, length = sys.argv[1], int(sys.argv[2])
    lm = Dory2(name, "mps")
    ids = Tokenizer.from_file(str(lm.snapshot / "tokenizer.json"))
    ids = ids.encode(TEXT, add_special_tokens=False).ids
    stride = (len(ids) - PROMPT_LEN) // (BATCH - 1)
    prompts = [ids[i * stride : i * stride + PROMPT_LEN] for i in range(BATCH)]
    greedy, top = decode(lm, prompts, PROMPT_LEN + NEW_TOKENS)
    sampler = torch.Generator(lm.device).manual_seed(0)
    sequences, sequences_top = decode(lm, prompts, length, sampler)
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
