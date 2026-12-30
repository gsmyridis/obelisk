"""Turns a checkpoint of Qwen3.5 that MLX quantized into the inputs of the model's graph.

This runs where the weights are, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from obelisk.nn.rope import rope_tables

from ..decoder_common import weight_adapters
from ..decoder_common.weight_adapters import LazyArrays, Renamed, packed
from .model_config import Qwen3_5Config


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray], config: Qwen3_5Config, *, max_seq_len: int
) -> Mapping[str, np.ndarray]:
    """Converts a checkpoint to what the graph of ``Qwen3_5ForCausalLM.trace_decode`` takes.

    It is :func:`.decoder_common.weight_adapters.convert_state_dict` with other layers in place of
    attention, and one more difference to the checkpoint. That rotates only the first elements of
    each query and key, and our kernels rotate whole heads. So the others get an angle of 0, and
    the elements of queries and keys are reordered such that the pairs are where the kernels expect
    them.

    Args:
        checkpoint: The arrays of the checkpoint by name. See the function above.
        config: The hyperparameters of the model.
        max_seq_len: The number of positions of the RoPE tables: what ``trace_decode`` got.
    """
    rotated = int(config.head_dim * config.partial_rotary_factor)
    order = _pairs_first(config.head_dim, rotated)

    def convert_mixer(
        checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str, layer: int
    ) -> LazyArrays:
        if config.layer_types[layer] == "linear_attention":
            return _convert_recurrence(checkpoint, f"{theirs}.linear_attn", ours)
        return _convert_attention(
            checkpoint, f"{theirs}.self_attn", ours, config, order
        )

    cos, sin = rope_tables(max_seq_len, rotated, config.rope_theta)
    fixed = ((0, 0), (0, (config.head_dim - rotated) // 2))
    return weight_adapters.convert_state_dict(
        Renamed(checkpoint, prefix="language_model."),
        config,
        max_seq_len=max_seq_len,
        convert_mixer=convert_mixer,
        tables=(np.pad(cos, fixed, constant_values=1.0), np.pad(sin, fixed)),
    )


def _pairs_first(head_dim: int, rotated: int) -> np.ndarray:
    """The order of a head's elements in which the pairs ``i, i + rotated / 2`` of its first
    ``rotated`` ones are ``i, i + head_dim / 2``."""
    pair = rotated // 2
    middle = rotated + head_dim // 2 - pair
    old = np.arange(head_dim)
    return np.concatenate(
        [old[:pair], old[rotated:middle], old[pair:rotated], old[middle:]]
    )


def _convert_recurrence(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str
) -> LazyArrays:
    projections = {
        "in_proj": ("in_proj_qkv", "in_proj_b", "in_proj_a"),
        "gate_proj": ("in_proj_z",),
        "out_proj": ("out_proj",),
    }
    return {
        **{
            f"{ours}_{name}_weight": packed(
                checkpoint, *(f"{theirs}.{part}.weight" for part in parts)
            )
            for name, parts in projections.items()
        },
        f"{ours}_conv": lambda: checkpoint[f"{theirs}.conv1d.weight"][..., 0],
        f"{ours}_decay_log": lambda: checkpoint[f"{theirs}.A_log"],
        f"{ours}_decay_bias": lambda: checkpoint[f"{theirs}.dt_bias"],
        f"{ours}_norm_weight": lambda: checkpoint[f"{theirs}.norm.weight"],
    }


def _convert_attention(
    checkpoint: Mapping[str, np.ndarray],
    theirs: str,
    ours: str,
    config: Qwen3_5Config,
    order: np.ndarray,
) -> LazyArrays:
    size, heads = config.head_dim, config.num_attention_heads
    # `q_proj` has the queries and the gate of the first head, then those of the second, and so on.
    outputs = np.arange(2 * heads * size).reshape(heads, 2, size)
    queries = outputs[:, 0, order].ravel()
    keys = np.arange(config.kv_dim).reshape(-1, size)[:, order].ravel()
    qkv = np.concatenate([keys, np.arange(config.kv_dim) + config.kv_dim])
    qkv = np.concatenate([queries, qkv + outputs.size])
    names = [f"{theirs}.{part}_proj.weight" for part in "qkv"]
    return {
        f"{ours}_qkv_proj_weight": packed(checkpoint, *names, outputs=qkv),
        f"{ours}_gate_proj_weight": packed(
            checkpoint, names[0], outputs=outputs[:, 1].ravel()
        ),
        f"{ours}_o_proj_weight": packed(checkpoint, f"{theirs}.o_proj.weight"),
        f"{ours}_q_norm_weight": lambda: checkpoint[f"{theirs}.q_norm.weight"][order],
        f"{ours}_k_norm_weight": lambda: checkpoint[f"{theirs}.k_norm.weight"][order],
    }
