"""Turns a checkpoint of Dory 2.0 into the inputs of the model's graph.

This runs where the weights are, so it does not need the compiler.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping

import numpy as np

from obelisk.arrays import from_bf16, to_bf16

from ..decoder_common.weight_adapters import LazyArrays, ProducedArrays, packed
from .model_config import Dory2Config


def convert_state_dict(
    checkpoint: Mapping[str, np.ndarray], config: Dory2Config, *, max_seq_len: int
) -> Mapping[str, np.ndarray]:
    """Converts a checkpoint to what the graph of ``Dory2ForCausalLM.trace_decode`` takes.

    See :func:`.decoder_common.weight_adapters.convert_state_dict` for what is common to all
    models. Here, what depends only on the loop is computed too, for ``config.num_loops`` loops.

    Args:
        checkpoint: The arrays of the checkpoint by name.
        config: The hyperparameters of the model.
        max_seq_len: Not used, because positions are in no table.
    """
    loops = _Loops(checkpoint, config)

    def tensor(name: str) -> Callable[[], np.ndarray]:
        return lambda: checkpoint[name]

    arrays: LazyArrays = {
        "embed_tokens_weight": tensor("model.embed_tokens.weight"),
        "norm_weight": tensor("model.norm_f.weight"),
        "lm_head_weight": packed(checkpoint, "lm_head.weight"),
        "update_proj_weight": packed(checkpoint, "model.state_update.proj.weight"),
        "update_proj_bias": tensor("model.state_update.proj.bias"),
    }
    seam = "model.loop_seam"
    for loop in range(config.num_loops):
        arrays[f"exits_{loop}_rate"] = functools.partial(loops.exit_rate, loop)
        if loop == 0:
            continue
        arrays["entry_norm_weight"] = tensor(f"{seam}.entry_norm.weight")
        entry = f"entries_{loop - 1}"
        arrays |= {
            f"{entry}_scale": loops.project(f"{seam}.entry_gamma", loop, plus=1.0),
            f"{entry}_shift": loops.project(f"{seam}.entry_beta", loop),
            f"{entry}_input_mix": loops.project(f"{seam}.input_mix", loop),
        }

    convert_mixer = {
        "linear_attention": _convert_recurrence,
        "full_attention": _convert_attention,
        "mlp": _convert_mlp,
    }
    for i, kind in enumerate(config.layer_types):
        theirs, ours = f"model.layers.{i}", f"layers_{i}"
        arrays[f"{ours}_norm_weight"] = tensor(f"{theirs}.norm.weight")
        arrays |= convert_mixer[kind](
            checkpoint, f"{theirs}.mixer", f"{ours}_mixer", config
        )
        if i < config.n_input_layers:
            continue
        theirs = f"{theirs}.loop_conditioning"
        for part in ("down_proj", "up_proj"):
            arrays[f"{ours}_{part}_weight"] = packed(
                checkpoint, f"{theirs}.{part}.weight"
            )
        # The output layers run after the last loop, and are told so.
        is_output = i in config.output_layers
        own = [config.num_loops - 1] if is_output else range(config.num_loops)
        for at, loop in enumerate(own):
            conditions = f"{ours}_conditions_{at}"
            arrays |= {
                f"{conditions}_scale": loops.project(
                    f"{theirs}.gamma_head", loop, plus=1.0
                ),
                f"{conditions}_shift": loops.project(f"{theirs}.beta_head", loop),
                f"{conditions}_adapter_gate": loops.project(
                    f"{theirs}.adapter_gate", loop
                ),
                f"{conditions}_gate": loops.project(
                    f"{theirs}.gate_head", loop, plus=1.0
                ),
            }
    return ProducedArrays(arrays)


class _Loops:
    """Computes what depends on the loop, in ``float32``."""

    def __init__(
        self, checkpoint: Mapping[str, np.ndarray], config: Dory2Config
    ) -> None:
        self._checkpoint = checkpoint
        self._config = config
        self._conditions: dict[int, np.ndarray] = {}

    def project(
        self, name: str, loop: int, *, plus: float = 0.0
    ) -> Callable[[], np.ndarray]:
        """The result of projection ``name`` for the vector of ``loop``, plus a number."""
        return lambda: to_bf16(self._linear(name, self._condition(loop)) + plus)

    def exit_rate(self, loop: int) -> np.ndarray:
        """How far the state moves at most: what the checkpoint applies in two steps."""
        raw = from_bf16(self._checkpoint["model.state_update.base_alpha_raw"])
        gate = self._linear("model.loop_seam.exit_gate", self._condition(loop))
        # The first loop starts from no other state that it could keep.
        prior = 1.0 if loop == 0 else 0.0
        return to_bf16((prior + gate) * np.logaddexp(0, raw))

    def _condition(self, loop: int) -> np.ndarray:
        """The vector that tells a layer which loop it runs in, and of how many."""
        if loop not in self._conditions:
            config = self._config
            size = config.loop_conditioning_hidden_size
            progress = (loop + 1) / config.num_loops
            budget = config.num_loops / config.loop_conditioning_max_loops
            x = np.concatenate([_waves(progress, size), _waves(budget, size)])
            x = self._linear("model.loop_conditioner.mlp.0", x)
            x = self._linear("model.loop_conditioner.mlp.2", x / (1 + np.exp(-x)))
            self._conditions[loop] = x
        return self._conditions[loop]

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        weight, bias = (
            from_bf16(self._checkpoint[f"{name}.{part}"]) for part in ("weight", "bias")
        )
        return weight @ x + bias


def _waves(value: float, size: int) -> np.ndarray:
    """A number as cosines and sines of ``size / 2`` frequencies, which fall from 100 to 1."""
    half = size // 2
    angles = value * 100.0 * 100.0 ** (-np.arange(half) / half)
    return np.concatenate([np.cos(angles), np.sin(angles)]).astype(np.float32)


def _convert_mlp(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str, config: Dory2Config
) -> LazyArrays:
    return {
        f"{ours}_{part}_weight": packed(checkpoint, f"{theirs}.{part}.weight")
        for part in ("up_proj", "down_proj")
    }


def _convert_attention(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str, config: Dory2Config
) -> LazyArrays:
    names = [f"{theirs}.{part}_proj.weight" for part in "qkv"]
    return {
        f"{ours}_qkv_proj_weight": packed(checkpoint, *names),
        f"{ours}_o_proj_weight": packed(checkpoint, f"{theirs}.o_proj.weight"),
    }


def _convert_recurrence(
    checkpoint: Mapping[str, np.ndarray], theirs: str, ours: str, config: Dory2Config
) -> LazyArrays:
    names = [f"{theirs}.{part}_proj.weight" for part in "qkvba"]
    groups = config.linear_num_key_heads

    def conv() -> np.ndarray:
        # Theirs has the values first, then the keys, and the query last.
        rows = checkpoint[f"{theirs}.conv1d.weight"][:, 0]
        query = groups * config.linear_key_head_dim
        keys = query * config.linear_num_householder
        value_rows, key_rows, query_rows = np.split(
            rows, [len(rows) - query - keys, len(rows) - query]
        )
        return np.concatenate([query_rows, key_rows, value_rows])

    return {
        f"{ours}_in_proj_weight": packed(checkpoint, *names),
        f"{ours}_gate_proj_weight": packed(checkpoint, f"{theirs}.z_proj.weight"),
        f"{ours}_out_proj_weight": packed(checkpoint, f"{theirs}.out_proj.weight"),
        f"{ours}_conv": conv,
        f"{ours}_decay_log": lambda: checkpoint[f"{theirs}.A_log"],
        f"{ours}_decay_bias": lambda: checkpoint[f"{theirs}.dt_bias"],
        f"{ours}_norm_weight": lambda: checkpoint[f"{theirs}.norm.weight"].reshape(
            groups, -1
        ),
    }
