"""Turns a checkpoint of Qwen3 MoE that MLX quantized into the inputs of the model's graph.

This runs where the weights are, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..decoder_common import weight_adapters
from ..decoder_common.weight_adapters import LazyArrays, dequantized, packed
from .model_config import Qwen3MoeConfig


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray], config: Qwen3MoeConfig, *, max_seq_len: int
) -> Mapping[str, np.ndarray]:
    """Converts a checkpoint to what the graph of ``Qwen3MoeForCausalLM.trace_decode`` takes.

    It is :func:`.decoder_common.weight_adapters.convert_state_dict` with other feed-forward
    layers. MLX has the matrices of all experts of a layer in one tensor.

    Args:
        checkpoint: The arrays of the checkpoint by name. See the function above.
        config: The hyperparameters of the model.
        max_seq_len: The number of positions of the RoPE tables: what ``trace_decode`` got.
    """
    return weight_adapters.convert_state_dict(
        checkpoint, config, max_seq_len=max_seq_len, convert_mlp=_convert_mlp
    )


def _convert_mlp(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str
) -> LazyArrays:
    """The inputs of one mixture of experts. See :data:`.weight_adapters.MlpAdapter`."""
    # The router has 8 bits, for which there is no type. It is less than 2% of what a step reads.
    router = dequantized(checkpoint, f"{theirs}.gate.weight")
    return {
        f"{ours}_router_weight": lambda: router().T,
        **{
            f"{ours}_{part}_weight": packed(
                checkpoint, f"{theirs}.switch_mlp.{part}.weight"
            )
            for part in ("gate_proj", "up_proj", "down_proj")
        },
    }
