"""Turns a HuggingFace checkpoint into the inputs of the model's graph.

The checkpoints of all architectures have the same names and layouts, except for the feed-forward
layers of GPT-OSS.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import numpy as np

from obelisk.nn.rope import rope_tables

from .model_config import DecoderConfig

type LazyArrays = dict[str, Callable[[], np.ndarray]]
"""Arrays by name, each made by a function when it is needed."""

type MlpAdapter = Callable[[Mapping[str, np.ndarray], str, str], LazyArrays]
"""Makes the inputs of one feed-forward layer from a checkpoint, the prefix of the layer's names
in it, and the prefix of the names of the inputs."""


def convert_dense_mlp(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str
) -> LazyArrays:
    """Converts a gated feed-forward layer. See :data:`MlpAdapter` for the arguments."""
    return {
        f"{ours}_{part}_weight": packed(checkpoint, f"{theirs}.{part}.weight")
        for part in ("gate_proj", "up_proj", "down_proj")
    }


def packed(
    checkpoint: Mapping[str, np.ndarray], *names: str
) -> Callable[[], np.ndarray]:
    """The weights, or the biases, of projections of the same input as those of one.

    HuggingFace stores a weight as ``[out, in]``, and our layers take ``[in, out]``.
    """
    return lambda: np.concatenate([checkpoint[name] for name in names]).T


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray],
    config: DecoderConfig,
    *,
    max_seq_len: int,
    convert_mlp: MlpAdapter = convert_dense_mlp,
) -> Mapping[str, np.ndarray]:
    """Converts a checkpoint to what the graph of :meth:`.DecoderForCausalLM.trace_decode` takes.

    The result has every input that is the same for all decode steps: the parameters and the
    RoPE tables. It fits ``weights_registry`` of :meth:`obelisk.engine.InferenceSession.init`.

    It differs from the checkpoint in three ways. Projections are transposed, because the
    model computes ``x @ W`` and PyTorch ``W @ x``. The projections to queries, keys and
    values are packed into one. And names have ``_`` for periods.

    Args:
        checkpoint: The arrays of the checkpoint by name, such as
            ``model.layers.0.mlp.up_proj.weight``. It is only read when an array of the
            result is, so it may load lazily. Elements are moved and never computed with, so
            bfloat16 is passed as the ``uint16`` array of its bits.
        config: The hyperparameters of the model.
        max_seq_len: The number of positions of the RoPE tables: what ``trace_decode`` got.
        convert_mlp: Converts each feed-forward layer.

    Returns:
        The array of each input by name. Each access to a parameter reads the checkpoint
        again and nothing is kept, so converting one at a time holds only one in memory.
        An array may be a view of the checkpoint, and not contiguous.
    """

    def tensor(name: str) -> Callable[[], np.ndarray]:
        return lambda: checkpoint[name]

    cos, sin = rope_tables(
        max_seq_len, config.head_dim, config.rope_theta, scaling=config.rope_scaling
    )
    arrays: LazyArrays = {
        "cos": lambda: cos,
        "sin": lambda: sin,
        "embed_tokens_weight": tensor("model.embed_tokens.weight"),
        "norm_weight": tensor("model.norm.weight"),
    }
    if not config.tie_word_embeddings:
        arrays["lm_head_weight"] = packed(checkpoint, "lm_head.weight")

    norms = ["input_layernorm", "post_attention_layernorm"]
    if config.qk_norm:
        norms += ["self_attn.q_norm", "self_attn.k_norm"]
    parameters = ["weight", "bias"] if config.attention_bias else ["weight"]
    for i in range(config.num_hidden_layers):
        theirs, ours = f"model.layers.{i}", f"layers_{i}"
        for module in norms:
            name = f"{ours}_{module.replace('.', '_')}_weight"
            arrays[name] = tensor(f"{theirs}.{module}.weight")
        for parameter in parameters:
            for name, parts in ("qkv", "qkv"), ("o", "o"):
                arrays[f"{ours}_self_attn_{name}_proj_{parameter}"] = packed(
                    checkpoint,
                    *(f"{theirs}.self_attn.{part}_proj.{parameter}" for part in parts),
                )
        if config.attention_sinks:
            arrays[f"{ours}_self_attn_sinks"] = tensor(f"{theirs}.self_attn.sinks")
        arrays |= convert_mlp(checkpoint, f"{theirs}.mlp", f"{ours}_mlp")
    return _LazyArrays(arrays)


class _LazyArrays(Mapping[str, np.ndarray]):
    """Arrays by name, each made by a function when it is asked for."""

    def __init__(self, arrays: Mapping[str, Callable[[], np.ndarray]]) -> None:
        self._arrays = arrays

    def __getitem__(self, name: str) -> np.ndarray:
        return self._arrays[name]()

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)
