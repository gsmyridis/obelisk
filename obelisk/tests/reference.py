"""SwiGLU and Qwen3 written out from their definitions, in float64 numpy.

They share nothing with the compiler: no rewrite, no fusion, no KV cache. ``config`` has the
fields of :class:`~obelisk.nn.Qwen3Config`, which cannot be imported without the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from obelisk.artifact import BufferRole, EmittedMojo
from obelisk.dtype import DType


def to_bf16(x: np.ndarray) -> np.ndarray:
    """The bits of ``x`` rounded to bfloat16, to nearest and to even on a tie."""
    bits = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def random_weights(emitted: EmittedMojo, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random bf16 weights: matrices around 0, the gains of norms around 1."""
    weights = {}
    for spec in (*emitted.buffers, *emitted.init_buffers):
        if spec.role is not BufferRole.WEIGHT:
            continue
        assert spec.dtype is DType.bfloat16
        shape = tuple(int(d) for d in spec.shape)
        low, high = (0.5, 1.5) if len(shape) == 1 else (-0.1, 0.1)
        weights[spec.name] = to_bf16(rng.uniform(low, high, shape))
    return weights


def rms_norm(x: np.ndarray, gain: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * gain


def swiglu(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    g = x @ gate
    return (g / (1 + np.exp(-g)) * (x @ up)) @ down


def rope_tables(config: Any, max_seq_len: int) -> dict[str, np.ndarray]:
    half = config.head_dim // 2
    angles = np.outer(np.arange(max_seq_len), config.rope_theta ** (-np.arange(half) / half))
    return {"cos": np.cos(angles).astype("f"), "sin": np.sin(angles).astype("f")}


def qwen3_logits(
    config: Any, bits: Mapping[str, np.ndarray], tokens: np.ndarray
) -> np.ndarray:
    """The logits after every token of ``tokens [batch, length]``, computed all at once."""
    w = {name: from_bf16(value) for name, value in bits.items()}
    batch, length = tokens.shape
    heads, kv_heads, dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    eps = config.rms_norm_eps
    half = dim // 2
    angles = np.outer(np.arange(length), config.rope_theta ** (-np.arange(half) / half))
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]

    def rotate(v: np.ndarray) -> np.ndarray:
        a, b = v[..., :half], v[..., half:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    x = w["embed_tokens_weight"][tokens]
    causal = np.tril(np.ones((length, length), bool))
    for i in range(config.num_hidden_layers):
        layer = f"layers_{i}"
        h = rms_norm(x, w[f"{layer}_input_layernorm_weight"], eps)
        qkv = h @ w[f"{layer}_self_attn_qkv_proj_weight"]
        qkv = qkv.reshape(batch, length, heads + 2 * kv_heads, dim)
        q, k, v = np.split(qkv, [heads, heads + kv_heads], axis=2)
        if config.qk_norm:
            q = rms_norm(q, w[f"{layer}_self_attn_q_norm_weight"], eps)
            k = rms_norm(k, w[f"{layer}_self_attn_k_norm_weight"], eps)
        q, k = rotate(q), rotate(k)
        k, v = (np.repeat(t, heads // kv_heads, axis=2) for t in (k, v))
        scores = np.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(dim)
        scores = np.where(causal, scores, -np.inf)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        out = np.einsum("bhqk,bkhd->bqhd", scores, v).reshape(batch, length, heads * dim)
        x = x + out @ w[f"{layer}_self_attn_o_proj_weight"]
        h = rms_norm(x, w[f"{layer}_post_attention_layernorm_weight"], eps)
        names = (f"{layer}_mlp_{part}_proj_weight" for part in ("gate", "up", "down"))
        x = x + swiglu(h, *(w[name] for name in names))
    head = w["embed_tokens_weight"].T if config.tie_word_embeddings else w["lm_head_weight"]
    return rms_norm(x, w["norm_weight"], eps) @ head
