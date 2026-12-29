"""Turns a HuggingFace checkpoint of GPT-OSS into the inputs of the model's graph.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import numpy as np

from obelisk import mxfp4

from ..decoder_common import weight_adapters
from ..decoder_common.weight_adapters import LazyArrays, packed
from .model_config import GptOssConfig


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray], config: GptOssConfig, *, max_seq_len: int
) -> Mapping[str, np.ndarray]:
    """Converts a checkpoint to what the graph of ``GptOssForCausalLM.trace_decode`` takes.

    It is :func:`.decoder_common.weight_adapters.convert_state_dict` with other feed-forward
    layers. The checkpoint has the gate and up projections of an expert in one tensor, with their
    outputs in turn, and stores the weights of the experts in 4 bits.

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

    def weight(part: str, outputs: slice) -> np.ndarray:
        blocks, scales = (
            checkpoint[f"{theirs}.experts.{part}_{kind}"][:, outputs]
            for kind in ("blocks", "scales")
        )
        return mxfp4.pack(blocks, scales)

    def bias(part: str, outputs: slice) -> np.ndarray:
        return checkpoint[f"{theirs}.experts.{part}_bias"][:, outputs]

    arrays: LazyArrays = {
        f"{ours}_router_{kind}": packed(checkpoint, f"{theirs}.router.{kind}")
        for kind in ("weight", "bias")
    }
    for name, part, outputs in (
        ("gate_proj", "gate_up_proj", slice(0, None, 2)),
        ("up_proj", "gate_up_proj", slice(1, None, 2)),
        ("down_proj", "down_proj", slice(None)),
    ):
        arrays[f"{ours}_{name}_weight"] = partial(weight, part, outputs)
        arrays[f"{ours}_{name}_bias"] = partial(bias, part, outputs)
    return arrays
