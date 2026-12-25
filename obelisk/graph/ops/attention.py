"""Op implementation for grouped-query decode attention."""

from __future__ import annotations

import math

from ..._native import NativeContext
from ..graph import Graph
from ..value import StrongTensorValueLike, TensorValue


def attention(
    qkv: StrongTensorValueLike,
    k_cache: StrongTensorValueLike,
    v_cache: StrongTensorValueLike,
    cos: StrongTensorValueLike,
    sin: StrongTensorValueLike,
    pos: StrongTensorValueLike,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    rms_norm_eps: float = 1e-6,
    q_norm: StrongTensorValueLike | None = None,
    k_norm: StrongTensorValueLike | None = None,
) -> TensorValue:
    """First-class grouped-query decode attention with RoPE, KV-cache append,
    and optional per-head QK RMSNorm (Qwen3 when ``q_norm`` and ``k_norm`` are set).
    """
    attn_scale = 1.0 / math.sqrt(head_dim) if scale is None else scale
    return Graph.current._add_op(
        "attention",
        NativeContext.add_attention,
        TensorValue(qkv),
        TensorValue(k_cache),
        TensorValue(v_cache),
        TensorValue(cos),
        TensorValue(sin),
        TensorValue(pos),
        num_heads,
        num_kv_heads,
        head_dim,
        attn_scale,
        rms_norm_eps,
        None if q_norm is None else TensorValue(q_norm),
        None if k_norm is None else TensorValue(k_norm),
    )
