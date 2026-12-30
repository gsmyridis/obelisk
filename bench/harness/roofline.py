"""The fastest possible decode step: the bytes it must move over the peak HBM bandwidth.

At small batch, decode is memory-bound: every step streams all the weights from HBM once, plus
the KV cache of each sequence. So no step can be faster than

    roofline_tpot = (weight_bytes + B * avg_context * kv_bytes_per_token) / peak_hbm_bw

The weight bytes come from the headers of the downloaded checkpoint. The token embedding table
is an exception: its rows are gathered, not streamed, unless the LM head is tied to it and
reads the full table. So an untied embedding does not count.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

from .config import slug


def hf_home() -> Path:
    """The HuggingFace cache."""
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def split_loops(model: str) -> tuple[str, int | None]:
    """The checkpoint that a name means, and how often its recurrent layers run.

    `NAME@4` is checkpoint `NAME` with 4 loops, for models that let the user choose. To the
    benchmark that is a model of its own, because its answers differ.
    """
    name, _, loops = model.partition("@")
    return name, int(loops) if loops else None


def find_snapshot(model: str) -> Path | None:
    """The downloaded checkpoint that the engines load, which is what the cache calls `main`."""
    repo_dir = hf_home() / "hub" / f"models--{slug(split_loops(model)[0])}"
    main = repo_dir / "refs" / "main"
    if not main.exists():
        return None
    snapshot = repo_dir / "snapshots" / main.read_text().strip()
    return snapshot if (snapshot / "config.json").exists() else None


def _tensor_bytes(path: Path) -> dict[str, int]:
    # A safetensors file starts with the length of its header (8 bytes, little-endian), then the
    # header: a JSON table of tensor name -> dtype, shape, data_offsets.
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {
        name: meta["data_offsets"][1] - meta["data_offsets"][0]
        for name, meta in header.items()
        if name != "__metadata__"
    }


def bytes_per_step(model: str) -> dict | None:
    """What a decode step moves, or None if the checkpoint is not downloaded.

    It is recorded with the results as `model_info`.
    """
    snap = find_snapshot(model)
    if snap is None:
        return None
    cfg = json.loads((snap / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)

    tensors: dict[str, int] = {}
    for p in snap.glob("*.safetensors"):
        tensors.update(_tensor_bytes(p))
    # A step of a text does not use what reads images.
    tensors = {n: b for n, b in tensors.items() if not n.startswith("vision_tower.")}
    if loops := split_loops(model)[1] or text_cfg.get("n_recurrent_loops"):
        tensors = _in_all_loops(tensors, text_cfg, loops)
    total = sum(tensors.values())
    # Its scales and biases too, if it is quantized.
    embed = sum(b for n, b in tensors.items() if "embed_tokens." in n)
    has_lm_head = any(n.endswith("lm_head.weight") for n in tensors)

    # Layers with a recurrence have a state of constant size instead of a KV cache.
    kinds = text_cfg.get("layer_types") or ["attention"] * text_cfg["num_hidden_layers"]
    if loops:
        kinds = [
            kind
            for i, kind in enumerate(kinds)
            for _ in range(loops if _is_recurrent(i, text_cfg) else 1)
        ]
    layers = sum(kind not in ("linear_attention", "mlp") for kind in kinds)
    heads = text_cfg["num_attention_heads"]
    kv_heads = text_cfg.get("num_key_value_heads", heads)
    head_dim = text_cfg.get("head_dim") or text_cfg["hidden_size"] // heads
    is_moe = any(
        k in text_cfg for k in ("num_experts", "num_local_experts", "n_routed_experts")
    )

    return {
        "model": model,
        "revision": snap.name,
        "param_bytes": total,
        # MoE: bytes per step depend on routing, so no simple roofline.
        "weight_bytes_per_step": None
        if is_moe
        else total - (embed if has_lm_head else 0),
        "tied_embeddings": not has_lm_head,
        "is_moe": is_moe,
        # K and V, every layer, bf16 (2 bytes).
        "kv_bytes_per_token": 2 * layers * kv_heads * head_dim * 2,
    }


def _is_recurrent(layer: int, cfg: dict) -> bool:
    """Whether a layer of Dory 2.0 runs in every loop."""
    return 0 <= layer - cfg["n_input_layers"] < cfg["n_recurrent_layers"]


def _in_all_loops(tensors: dict[str, int], cfg: dict, loops: int) -> dict[str, int]:
    """The bytes that a step of Dory 2.0 reads of each tensor, for as often as its layer runs."""
    read = {}
    for name, size in tensors.items():
        # These only make vectors that are the same in every step.
        is_adapter = "loop_conditioning" in name and "_proj" in name
        if "loop_" in name and not is_adapter:
            continue
        layer = re.search(r"\.layers\.(\d+)\.", name)
        times = loops if layer and _is_recurrent(int(layer[1]), cfg) else 1
        read[name] = size * (loops if "state_update" in name else times)
    return read


def roofline_tpot_s(
    info: dict | None,
    batch: int,
    prompt_len: int,
    decode_len: int,
    peak_bw: float | None,
) -> float | None:
    """The roofline, or None if the checkpoint or the bandwidth is unknown, or the bytes depend on
    the routing."""
    if info is None or info.get("weight_bytes_per_step") is None or not peak_bw:
        return None
    avg_context = prompt_len + decode_len / 2
    step_bytes = (
        info["weight_bytes_per_step"] + batch * avg_context * info["kv_bytes_per_token"]
    )
    return step_bytes / peak_bw
