"""Bytes a decode step must move, read straight from the downloaded checkpoint.

At small batch, decode is memory-bound: every step streams all the weights from HBM
once, plus each sequence's KV cache. So the fastest possible step is

    roofline_tpot = (weight_bytes + B * avg_context * kv_bytes_per_token) / peak_hbm_bw

Weight bytes come from safetensors headers (8-byte little-endian length, then a JSON
table of tensor name -> dtype, shape, data_offsets), so no torch/safetensors import is
needed. One subtlety: the token-embedding table is *gathered* (B rows read), not
streamed — unless the LM head is tied to it, in which case the full table is read as
the LM head. So an untied embedding is excluded from the per-step bytes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path


def find_snapshot(model: str, hf_home: Path) -> Path | None:
    repo_dir = hf_home / "hub" / f"models--{model.replace('/', '--')}" / "snapshots"
    snaps = sorted(repo_dir.glob("*/config.json"), key=lambda p: p.stat().st_mtime)
    return snaps[-1].parent if snaps else None


def _tensor_bytes(path: Path) -> dict[str, int]:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {
        name: meta["data_offsets"][1] - meta["data_offsets"][0]
        for name, meta in header.items()
        if name != "__metadata__"
    }


def model_info(model: str, hf_home: Path) -> dict | None:
    """Per-step byte counts for a dense decoder, or None if the weights aren't downloaded."""
    snap = find_snapshot(model, hf_home)
    if snap is None:
        return None
    cfg = json.loads((snap / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)

    tensors: dict[str, int] = {}
    for p in snap.glob("*.safetensors"):
        tensors.update(_tensor_bytes(p))
    total = sum(tensors.values())
    embed = sum(b for n, b in tensors.items() if n.endswith("embed_tokens.weight"))
    has_lm_head = any(n.endswith("lm_head.weight") for n in tensors)

    layers = text_cfg["num_hidden_layers"]
    heads = text_cfg["num_attention_heads"]
    kv_heads = text_cfg.get("num_key_value_heads", heads)
    head_dim = text_cfg.get("head_dim") or text_cfg["hidden_size"] // heads
    is_moe = any(k in text_cfg for k in ("num_experts", "num_local_experts", "n_routed_experts"))

    return {
        "model": model,
        "revision": snap.name,
        "param_bytes": total,
        # MoE: bytes per step depend on routing, so no simple roofline.
        "weight_bytes_per_step": None if is_moe else total - (embed if has_lm_head else 0),
        "tied_embeddings": not has_lm_head,
        "is_moe": is_moe,
        # K and V, every layer, bf16 (2 bytes).
        "kv_bytes_per_token": 2 * layers * kv_heads * head_dim * 2,
    }


def roofline_tpot_s(info: dict, batch: int, prompt_len: int, decode_len: int, peak_bw: float) -> float | None:
    if info is None or info.get("weight_bytes_per_step") is None or not peak_bw:
        return None
    avg_context = prompt_len + decode_len / 2
    step_bytes = info["weight_bytes_per_step"] + batch * avg_context * info["kv_bytes_per_token"]
    return step_bytes / peak_bw
