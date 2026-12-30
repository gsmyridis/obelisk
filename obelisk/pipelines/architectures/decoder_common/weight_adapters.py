"""Turns a HuggingFace checkpoint into the inputs of the model's graph.

The checkpoints of all architectures have the same names and layouts, except for the feed-forward
layers of GPT-OSS.

This runs where the weights are, on the GPU machine, so it does not need the compiler.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import numpy as np

from obelisk import affine4
from obelisk.arrays import to_bf16
from obelisk.nn.rope import rope_tables

from .model_config import DecoderConfig

type LazyArrays = dict[str, Callable[[], np.ndarray]]
"""Arrays by name, each made by a function when it is needed."""

type MlpAdapter = Callable[[Mapping[str, np.ndarray], str, str], LazyArrays]
"""Makes the inputs of one feed-forward layer from a checkpoint, the prefix of the layer's names
in it, and the prefix of the names of the inputs."""


type MixerAdapter = Callable[[Mapping[str, np.ndarray], str, str, int], LazyArrays]
"""Makes the inputs of one attention layer, or of what a model has in its place.

Its arguments are a checkpoint, the prefix of the decoder layer's names in it, the prefix of the
names of the inputs, and the number of the layer."""


class Renamed(Mapping[str, np.ndarray]):
    """The arrays whose names start with ``prefix``, by the rest of their names."""

    def __init__(self, arrays: Mapping[str, np.ndarray], *, prefix: str) -> None:
        self._arrays = arrays
        self._prefix = prefix

    def __getitem__(self, name: str) -> np.ndarray:
        return self._arrays[self._prefix + name]

    def __iter__(self) -> Iterator[str]:
        for name in self._arrays:
            if name.startswith(self._prefix):
                yield name.removeprefix(self._prefix)

    def __len__(self) -> int:
        return sum(1 for _ in self)


def convert_dense_mlp(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str
) -> LazyArrays:
    """Converts a gated feed-forward layer. See :data:`MlpAdapter` for the arguments."""
    return {
        f"{ours}_{part}_weight": packed(checkpoint, f"{theirs}.{part}.weight")
        for part in ("gate_proj", "up_proj", "down_proj")
    }


def packed(
    checkpoint: Mapping[str, np.ndarray],
    *names: str,
    outputs: np.ndarray | None = None,
) -> Callable[[], np.ndarray]:
    """The weights, or the biases, of projections of the same input as those of one.

    ``outputs`` chooses some of all their outputs, or another order.

    HuggingFace stores a weight as ``[out, in]``, and our layers take ``[in, out]``. Weights that
    MLX quantized come with scales and offsets, and :func:`obelisk.affine4.pack` keeps their order.
    """

    def joined(kind: str) -> np.ndarray:
        arrays = [checkpoint[name.removesuffix("weight") + kind] for name in names]
        array = np.concatenate(arrays)
        return array if outputs is None else array[outputs]

    if not _is_quantized(checkpoint, names[0]):
        kind = "" if names[0].endswith("bias") else "weight"
        return lambda: joined(kind).T
    return lambda: affine4.pack(*map(joined, _QUANTIZED))


_QUANTIZED = ("weight", "scales", "biases")
"""The arrays that MLX stores for a matrix: the codes and what they are multiplied with."""


def _is_quantized(checkpoint: Mapping[str, np.ndarray], name: str) -> bool:
    return name.removesuffix("weight") + "scales" in checkpoint


def dequantized(
    checkpoint: Mapping[str, np.ndarray], name: str
) -> Callable[[], np.ndarray]:
    """A matrix in ``bf16`` as the checkpoint has it, also if MLX quantized it."""
    if not _is_quantized(checkpoint, name):
        return lambda: checkpoint[name]

    def table() -> np.ndarray:
        parts = [checkpoint[name.removesuffix("weight") + kind] for kind in _QUANTIZED]
        rows = len(parts[0])
        # In pieces, because a table in `float32` is 8 times as large as its codes.
        pieces = [slice(at, at + 4096) for at in range(0, rows, 4096)]
        return np.concatenate(
            [
                to_bf16(affine4.dequantize(*(p[piece] for p in parts)))
                for piece in pieces
            ]
        )

    return table


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray],
    config: DecoderConfig,
    *,
    max_seq_len: int,
    convert_mlp: MlpAdapter = convert_dense_mlp,
    convert_mixer: MixerAdapter | None = None,
    tables: tuple[np.ndarray, np.ndarray] | None = None,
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
        convert_mixer: Converts each attention layer, or what the model has in its place. Defaults
            to what most architectures have.
        tables: The RoPE tables, if they are not those of the config.

    Returns:
        The array of each input by name. Each access to a parameter reads the checkpoint
        again and nothing is kept, so converting one at a time holds only one in memory.
        An array may be a view of the checkpoint, and not contiguous.
    """

    def tensor(name: str) -> Callable[[], np.ndarray]:
        return lambda: checkpoint[name]

    cos, sin = tables or rope_tables(
        max_seq_len, config.head_dim, config.rope_theta, scaling=config.rope_scaling
    )
    arrays: LazyArrays = {
        "cos": lambda: cos,
        "sin": lambda: sin,
        "embed_tokens_weight": dequantized(checkpoint, "model.embed_tokens.weight"),
        "norm_weight": tensor("model.norm.weight"),
    }
    if not config.tie_word_embeddings:
        arrays["lm_head_weight"] = packed(checkpoint, "lm_head.weight")
    elif config.weight_dtype is not None:
        arrays["lm_head_weight"] = packed(checkpoint, "model.embed_tokens.weight")

    def convert_attention(
        checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str, layer: int
    ) -> LazyArrays:
        parameters = ["weight", "bias"] if config.attention_bias else ["weight"]
        converted = {
            f"{ours}_{name}_proj_{parameter}": packed(
                checkpoint,
                *(f"{theirs}.self_attn.{part}_proj.{parameter}" for part in name),
            )
            for parameter in parameters
            for name in ("qkv", "o")
        }
        if config.qk_norm:
            for norm in ("q_norm", "k_norm"):
                converted[f"{ours}_{norm}_weight"] = tensor(
                    f"{theirs}.self_attn.{norm}.weight"
                )
        if config.attention_sinks:
            converted[f"{ours}_sinks"] = tensor(f"{theirs}.self_attn.sinks")
        return converted

    for i in range(config.num_hidden_layers):
        theirs, ours = f"model.layers.{i}", f"layers_{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            arrays[f"{ours}_{norm}_weight"] = tensor(f"{theirs}.{norm}.weight")
        convert = convert_mixer or convert_attention
        arrays |= convert(checkpoint, theirs, f"{ours}_self_attn", i)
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
