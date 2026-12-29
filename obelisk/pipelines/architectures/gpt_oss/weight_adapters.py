"""Turns a HuggingFace checkpoint of GPT-OSS into the inputs of the model's graph.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import numpy as np

from ..decoder_common import weight_adapters
from ..decoder_common.weight_adapters import LazyArrays, packed
from .model_config import GptOssConfig

_MXFP4_MAGNITUDES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
MXFP4_VALUES = np.concatenate([_MXFP4_MAGNITUDES, -_MXFP4_MAGNITUDES])
"""The value of each of the 16 codes of MXFP4, before the scale of its block."""

_SCALE_BIAS = 127
"""What is subtracted from a scale byte to get the power of two that it stands for."""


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


def mxfp4_to_bfloat16(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decodes MXFP4, without rounding.

    Args:
        blocks: The 4-bit codes, of shape ``[..., num_blocks, 16]``. A block has 32, and the first
            of the two in a byte is in its low bits.
        scales: The power of two of each block, of shape ``[..., num_blocks]``.

    Returns:
        The bits of the values in bfloat16, of shape ``[..., num_blocks * 32]``.
    """
    # Every value of a code times every scale, so that decoding is one lookup per element.
    # The largest scales give values beyond float32, which become infinite.
    exponents = np.arange(256, dtype=np.int32) - _SCALE_BIAS
    with np.errstate(over="ignore"):
        values = np.ldexp(MXFP4_VALUES, exponents[:, None])
    table = (values.view(np.uint32) >> 16).astype(np.uint16)
    codes = np.stack([blocks & 0xF, blocks >> 4], axis=-1)
    decoded = table[scales[..., None, None], codes]
    return decoded.reshape(*scales.shape[:-1], -1)


def _convert_mlp(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str
) -> LazyArrays:
    """The inputs of one mixture of experts. See :data:`.weight_adapters.MlpAdapter`."""

    def weight(part: str, outputs: slice) -> np.ndarray:
        blocks, scales = (
            checkpoint[f"{theirs}.experts.{part}_{kind}"][:, outputs]
            for kind in ("blocks", "scales")
        )
        return mxfp4_to_bfloat16(blocks, scales).swapaxes(1, 2)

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
