"""Turns a HuggingFace checkpoint into the inputs of the model's graph.

The checkpoints of Qwen3 and Llama 3 have the same names and layouts.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import numpy as np

from obelisk.nn.rope import rope_tables

from .model_config import DecoderConfig


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray], config: DecoderConfig, *, max_seq_len: int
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

    Returns:
        The array of each input by name. Each access to a parameter reads the checkpoint
        again and nothing is kept, so converting one at a time holds only one in memory.
        An array may be a view of the checkpoint, and not contiguous.
    """

    def tensor(module: str) -> Callable[[], np.ndarray]:
        return lambda: checkpoint[f"{module}.weight"]

    def projection(module: str) -> Callable[[], np.ndarray]:
        return lambda: checkpoint[f"{module}.weight"].T

    def packed_projection(*modules: str) -> Callable[[], np.ndarray]:
        return lambda: np.concatenate([checkpoint[f"{m}.weight"] for m in modules]).T

    cos, sin = rope_tables(
        max_seq_len, config.head_dim, config.rope_theta, scaling=config.rope_scaling
    )
    arrays: dict[str, Callable[[], np.ndarray]] = {
        "cos": lambda: cos,
        "sin": lambda: sin,
        "embed_tokens_weight": tensor("model.embed_tokens"),
        "norm_weight": tensor("model.norm"),
    }
    if not config.tie_word_embeddings:
        arrays["lm_head_weight"] = projection("lm_head")

    norms = ["input_layernorm", "post_attention_layernorm"]
    if config.qk_norm:
        norms += ["self_attn.q_norm", "self_attn.k_norm"]
    projections = ["self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    for i in range(config.num_hidden_layers):
        theirs, ours = f"model.layers.{i}", f"layers_{i}"
        for module in norms:
            name = f"{ours}_{module.replace('.', '_')}_weight"
            arrays[name] = tensor(f"{theirs}.{module}")
        for module in projections:
            name = f"{ours}_{module.replace('.', '_')}_weight"
            arrays[name] = projection(f"{theirs}.{module}")
        arrays[f"{ours}_self_attn_qkv_proj_weight"] = packed_projection(
            *(f"{theirs}.self_attn.{part}_proj" for part in "qkv")
        )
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
