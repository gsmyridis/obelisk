"""Convert a HuggingFace Qwen3 checkpoint to the raw arrays an Obelisk megakernel loads.

Obelisk computes `x @ W` with `W` of shape `[in, out]`, and PyTorch stores `[out, in]`, so
every projection is transposed. Q, K and V are one packed projection. Values stay bf16 and
are only moved, as uint16, because numpy has no bf16.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np


class Checkpoint:
    """The bf16 tensors of a snapshot, memory-mapped."""

    def __init__(self, snapshot: Path):
        self._tensors: dict[str, tuple[Path, int, list[int]]] = {}
        for path in sorted(snapshot.glob("*.safetensors")):
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if meta["dtype"] != "BF16":
                    raise RuntimeError(f"{name} is {meta['dtype']}; the megakernel expects BF16")
                self._tensors[name] = (path, 8 + n + meta["data_offsets"][0], meta["shape"])

    def __getitem__(self, name: str) -> np.ndarray:
        path, offset, shape = self._tensors[name]
        return np.memmap(path, dtype=np.uint16, mode="r", offset=offset, shape=tuple(shape))


def weight(name: str, ckpt: Checkpoint) -> np.ndarray:
    """The megakernel's parameter `name`, such as `layers_0_mlp_up_proj_weight`."""
    if name == "embed_tokens_weight":
        return ckpt["model.embed_tokens.weight"]
    if name == "norm_weight":
        return ckpt["model.norm.weight"]
    if name == "lm_head_weight":
        return ckpt["lm_head.weight"].T
    m = re.fullmatch(r"layers_(\d+)_(self_attn|mlp)_(\w+)_weight", name)
    if m:
        layer, block, part = m.groups()
        prefix = f"model.layers.{layer}.{block}"
        if part == "qkv_proj":
            return np.concatenate([ckpt[f"{prefix}.{p}_proj.weight"] for p in "qkv"]).T
        tensor = ckpt[f"{prefix}.{part}.weight"]
        return tensor.T if part.endswith("_proj") else tensor
    m = re.fullmatch(r"layers_(\d+)_(input_layernorm|post_attention_layernorm)_weight", name)
    if m:
        return ckpt[f"model.layers.{m[1]}.{m[2]}.weight"]
    raise RuntimeError(f"no rule to load the parameter {name!r} from a Qwen3 checkpoint")


def rope_tables(max_seq_len: int, head_dim: int, theta: float) -> dict[str, np.ndarray]:
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.outer(np.arange(max_seq_len), inv_freq)
    return {"cos": np.cos(angles).astype(np.float32), "sin": np.sin(angles).astype(np.float32)}


def check_config(manifest: dict, snapshot: Path) -> None:
    """Fails if the megakernel was compiled for other hyperparameters than the checkpoint's."""
    hf = json.loads((snapshot / "config.json").read_text())
    ours = dict(manifest["config"])
    # transformers 5 nests rope_theta, transformers 4 does not.
    hf.setdefault("rope_theta", (hf.get("rope_parameters") or {}).get("rope_theta"))
    names = [
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "vocab_size", "rms_norm_eps", "rope_theta",
        "tie_word_embeddings",
    ]
    wrong = {n: (ours[n], hf.get(n)) for n in names if ours[n] != hf.get(n)}
    if wrong:
        raise RuntimeError(f"(compiled, checkpoint) values differ: {wrong}")


def convert(manifest: dict, snapshot: Path, out: Path) -> None:
    """Writes one `<name>.npy` per weight and RoPE table, unless `out` is already complete."""
    stamp = out / ".complete"
    want = json.dumps(["npy", snapshot.name, manifest["max_seq_len"], manifest["config"], manifest["weights"]])
    if stamp.exists() and stamp.read_text() == want:
        return
    out.mkdir(parents=True, exist_ok=True)
    check_config(manifest, snapshot)
    ckpt = Checkpoint(snapshot)
    for name in manifest["weights"]:
        np.save(out / f"{name}.npy", np.ascontiguousarray(weight(name, ckpt)))
    cfg = manifest["config"]
    for name, table in rope_tables(manifest["max_seq_len"], cfg["head_dim"], cfg["rope_theta"]).items():
        np.save(out / f"{name}.npy", table)
    stamp.write_text(want)
