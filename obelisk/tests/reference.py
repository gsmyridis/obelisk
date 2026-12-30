"""SwiGLU, Qwen3, Llama 3, GPT-OSS and Dory 2.0 written out from their definitions, in float64.

They share nothing with the compiler: no rewrite, no fusion, no KV cache. The tests of emitted
code compare with them, both on the host and on an H100.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping

import numpy as np

from obelisk import affine4
from obelisk.arrays import to_bf16
from obelisk.artifact import BufferRole, EmittedMojo
from obelisk.dtype import DType
from obelisk.metal.artifact import EmittedMetal
from obelisk.nn import YarnRopeScaling
from obelisk.pipelines.architectures.decoder_common import DecoderConfig
from obelisk.pipelines.architectures.dory2 import Dory2Config


def from_bf16(bits: np.ndarray) -> np.ndarray:
    """The float64 values of the bits of bfloat16 numbers."""
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def from_mxfp4(words: np.ndarray) -> np.ndarray:
    """The float64 values of ``[..., 17 * groups, columns]`` words with 4-bit elements, of shape
    ``[..., 128 * groups, columns]``."""
    *stack, _, cols = words.shape
    groups = words.reshape(*stack, -1, 17, 1, cols)
    # Where a word has the bits of each of its codes, lowest first.
    places = np.array(
        [
            [6, 7, 8, 15],
            [22, 23, 24, 31],
            [10, 11, 12, 19],
            [26, 27, 28, 3],
            [16, 17, 18, 25],
            [0, 1, 2, 9],
            [4, 5, 30, 13],
            [20, 21, 14, 29],
        ],
        np.uint32,
    )
    codes = sum(
        (groups[..., :16, :, :] >> place[:, None] & 1) << bit
        for bit, place in enumerate(places.T)
    )
    scales = (
        groups[..., 16:, :, :] >> np.arange(0, 32, 8, dtype=np.uint32)[:, None] & 255
    )
    magnitudes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])[codes & 7]
    values = np.where(codes & 8, -magnitudes, magnitudes)
    values = values.reshape(*stack, -1, 4, 32, cols)
    scales = scales.reshape(*stack, -1, 4, 1, cols).astype(np.float64)
    return (values * 2.0 ** (scales - 127)).reshape(*stack, -1, cols)


def from_affine4(rows: np.ndarray) -> np.ndarray:
    """The float64 values of rows of 4-bit elements, with the outputs last."""
    # There are 8 words of codes for each of factors, which are padded to 4.
    in_dim = next(
        n for n in itertools.count(64, 64) if affine4.row_words(n) == rows.shape[-1]
    )
    return affine4.unpack(rows, in_dim).swapaxes(-1, -2).astype(np.float64)


def weight_values(
    bits: Mapping[str, np.ndarray], packed: DType = DType.mxfp4
) -> dict[str, np.ndarray]:
    """The float64 values of weights by name, given as the engine takes them. Those of 4 bits have
    type ``packed``."""
    unpack = from_affine4 if packed is DType.affine4 else from_mxfp4
    return {
        name: unpack(array) if array.dtype == np.uint32 else from_bf16(array)
        for name, array in bits.items()
    }


def assert_rows_close(
    got: np.ndarray, expected: np.ndarray, tol: float | np.ndarray
) -> None:
    """Fails unless ``got`` is within ``tol`` of ``expected``, relative to the RMS of each row.

    ``tol`` is one number, or one for each row in an array of shape ``[rows, 1]``.

    Dot products cancel, so a bound relative to each element would reject correct results
    near zero.
    """
    assert got.shape == expected.shape, f"{got.shape} is not {expected.shape}"
    bound = tol * np.sqrt((expected**2).mean(-1, keepdims=True)) + 1e-6
    # Written so that NaN fails.
    wrong = ~(np.abs(got - expected) <= bound)
    assert not wrong.any(), (
        f"{wrong.sum()} of {wrong.size} elements differ, first {np.argwhere(wrong)[0]}"
    )


def random_weights(
    emitted: EmittedMojo | EmittedMetal, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Random weights of bf16 or 4 bits: the gains of norms around 1, and everything else around 0.

    Biases and the sinks of attention are of the size of what they are added to or compared with, so
    that a result without them is far off.
    """
    weights = {}
    stored = emitted.stored if isinstance(emitted, EmittedMetal) else ()
    affine = {buffer.name for buffer in stored if buffer.dtype is DType.affine4}
    for spec in (*emitted.buffers, *emitted.init_buffers):
        if spec.role is not BufferRole.WEIGHT:
            continue
        shape = tuple(int(d) for d in spec.shape)
        if spec.dtype is DType.uint32:
            # Any codes, and scales for elements up to 0.1. The last word of 17 has the scales.
            words = rng.integers(0, 1 << 32, shape, np.uint32)
            if spec.name in affine:
                weights[spec.name] = _random_affine4(words, rng)
                continue
            scales = rng.integers(119, 122, (*shape, 4), np.uint8).view(np.uint32)
            words[..., 16::17, :] = scales[..., 16::17, :, 0]
            weights[spec.name] = words
            continue
        assert spec.dtype is DType.bfloat16
        if spec.name.endswith("norm_weight"):
            low, high = 0.5, 1.5
        elif spec.name.endswith("weight"):
            low, high = -0.1, 0.1
        else:
            low, high = -1.0, 1.0
        weights[spec.name] = to_bf16(rng.uniform(low, high, shape))
    return weights


def _random_affine4(words: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The rows with the codes of ``words``, and factors for elements within 0.1."""
    in_dim = next(
        n for n in itertools.count(64, 64) if affine4.row_words(n) == words.shape[-1]
    )
    shape = (*words.shape[:-1], in_dim // affine4.GROUP)
    scales = rng.uniform(0.005, 0.012, shape)
    offsets = -scales * rng.uniform(6, 9, shape)
    return affine4.pack(words[..., : in_dim // 8], to_bf16(scales), to_bf16(offsets))


def rms_norm(x: np.ndarray, gain: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * gain


def biased_mlp(x: np.ndarray, bits: Mapping[str, np.ndarray]) -> np.ndarray:
    """Two linear layers with a bias each and ReLU in between, in a ``Sequential``."""
    w = weight_values(bits)
    h = np.maximum(x @ w["p_0_weight"] + w["p_0_bias"], 0)
    return h @ w["p_2_weight"] + w["p_2_bias"]


def swiglu(
    x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray
) -> np.ndarray:
    g = x @ gate
    return (g / (1 + np.exp(-g)) * (x @ up)) @ down


def swiglu_block(
    x: np.ndarray, bits: Mapping[str, np.ndarray], eps: float
) -> np.ndarray:
    """What :class:`~obelisk.nn.SwiGLUBlock` computes, given the bits of its weights."""
    parts = (from_bf16(bits[f"mlp_{p}_proj_weight"]) for p in ("gate", "up", "down"))
    return x + swiglu(rms_norm(x, from_bf16(bits["norm_weight"]), eps), *parts)


def mixture_of_experts(
    x: np.ndarray, w: Mapping[str, np.ndarray], *, experts_per_token: int, clamp: float
) -> np.ndarray:
    """What the mixture of experts of GPT-OSS returns for each row of ``x``, one token and one
    expert after the other. Matrices of 4-bit elements may have more rows, which are padding."""
    scores = x @ w["router_weight"] + w["router_bias"]
    out = np.zeros_like(x)
    for row, token in enumerate(x):
        best = np.argsort(-scores[row], kind="stable")[:experts_per_token]
        weights = np.exp(scores[row, best] - scores[row, best].max())
        weights /= weights.sum()
        for weight, e in zip(weights, best, strict=True):
            gate, up = (
                token @ w[f"{part}_proj_weight"][e][: len(token)]
                + w[f"{part}_proj_bias"][e]
                for part in ("gate", "up")
            )
            gate, up = np.minimum(gate, clamp), np.clip(up, -clamp, clamp)
            hidden = gate / (1 + np.exp(-1.702 * gate)) * (up + 1)
            out[row] += weight * (
                hidden @ w["down_proj_weight"][e][: len(hidden)]
                + w["down_proj_bias"][e]
            )
    return out


def expert_margins(
    x: np.ndarray, w: Mapping[str, np.ndarray], *, experts_per_token: int
) -> np.ndarray:
    """By how much the lowest score of an expert that is used exceeds the highest of one that is
    not, for each row of ``x``."""
    scores = np.sort(x @ w["router_weight"] + w["router_bias"], -1)[:, ::-1]
    return scores[:, experts_per_token - 1] - scores[:, experts_per_token]


type Mlp = Callable[[np.ndarray, Mapping[str, np.ndarray]], np.ndarray]
"""A feed-forward layer: its result from its input and its weights by name."""


def rope_frequencies(config: DecoderConfig) -> np.ndarray:
    """The angle per position of each pair of a head, by the definition of the RoPE types
    ``llama3``, a case distinction, and ``yarn``, a ramp over the positions of the pairs."""
    half = config.head_dim // 2
    assert config.rope_theta is not None
    log_theta = np.log(config.rope_theta)
    frequencies = config.rope_theta ** (-np.arange(half) / half)
    if (scaling := config.rope_scaling) is None:
        return frequencies
    if isinstance(scaling, YarnRopeScaling):

        def pair_with_turns(turns: float) -> float:
            context = scaling.original_max_position_embeddings
            return half * np.log(context / (turns * 2 * np.pi)) / log_theta

        low = pair_with_turns(scaling.beta_fast)
        high = pair_with_turns(scaling.beta_slow)
        ramp = np.clip((np.arange(half) - low) / (high - low), 0, 1)
        return frequencies / scaling.factor * ramp + frequencies * (1 - ramp)

    def scaled(frequency: float) -> float:
        wavelength = 2 * np.pi / frequency
        context = scaling.original_max_position_embeddings
        low, high = scaling.low_freq_factor, scaling.high_freq_factor
        if wavelength < context / high:
            return frequency
        if wavelength > context / low:
            return frequency / scaling.factor
        smooth = (context / wavelength - low) / (high - low)
        return (1 - smooth) * frequency / scaling.factor + smooth * frequency

    return np.array([scaled(frequency) for frequency in frequencies])


def decoder_logits(
    config: DecoderConfig,
    bits: Mapping[str, np.ndarray],
    tokens: np.ndarray,
    mlp: Mlp | None = None,
) -> np.ndarray:
    """The logits after every token of ``tokens [batch, length]``, computed all at once.

    ``mlp`` computes a feed-forward layer from its input ``[tokens, hidden_size]`` and its
    weights by name. The default is a SwiGLU.
    """
    w = weight_values(bits, config.weight_dtype or DType.mxfp4)
    batch, length = tokens.shape
    heads, kv_heads, dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    eps = config.rms_norm_eps
    half = dim // 2
    angles = np.outer(np.arange(length), rope_frequencies(config))
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    if isinstance(config.rope_scaling, YarnRopeScaling):
        # The rotated queries and keys, and nothing else, are also made longer.
        length_factor = 0.1 * np.log(config.rope_scaling.factor) + 1
        cos, sin = cos * length_factor, sin * length_factor

    def rotate(v: np.ndarray) -> np.ndarray:
        a, b = v[..., :half], v[..., half:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    x = w["embed_tokens_weight"][tokens]
    causal = np.tril(np.ones((length, length), bool))
    for i in range(config.num_hidden_layers):
        layer = f"layers_{i}"
        h = rms_norm(x, w[f"{layer}_input_layernorm_weight"], eps)
        qkv = h @ w[f"{layer}_self_attn_qkv_proj_weight"]
        if config.attention_bias:
            qkv = qkv + w[f"{layer}_self_attn_qkv_proj_bias"]
        qkv = qkv.reshape(batch, length, heads + 2 * kv_heads, dim)
        q, k, v = np.split(qkv, [heads, heads + kv_heads], axis=2)
        if config.qk_norm:
            q = rms_norm(q, w[f"{layer}_self_attn_q_norm_weight"], eps)
            k = rms_norm(k, w[f"{layer}_self_attn_k_norm_weight"], eps)
        q, k = rotate(q), rotate(k)
        k, v = (np.repeat(t, heads // kv_heads, axis=2) for t in (k, v))
        scores = np.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(dim)
        seen = causal
        if (window := config.attention_window(i)) is not None:
            seen = causal & ~np.tril(causal, -window)
        scores = np.where(seen, scores, -np.inf)
        # One more column for the sink, which has no value to add.
        sinks = np.full((heads, 1), -np.inf)
        if config.attention_sinks:
            sinks = w[f"{layer}_self_attn_sinks"][:, None]
        sinks = np.broadcast_to(sinks, (batch, heads, length))[..., None]
        scores = np.concatenate([scores, sinks], -1)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores = (scores / scores.sum(-1, keepdims=True))[..., :-1]
        out = np.einsum("bhqk,bkhd->bqhd", scores, v).reshape(
            batch, length, heads * dim
        )
        x = x + out @ w[f"{layer}_self_attn_o_proj_weight"]
        if config.attention_bias:
            x = x + w[f"{layer}_self_attn_o_proj_bias"]
        h = rms_norm(x, w[f"{layer}_post_attention_layernorm_weight"], eps)
        prefix = f"{layer}_mlp_"
        parts = {
            name.removeprefix(prefix): value
            for name, value in w.items()
            if name.startswith(prefix)
        }
        if mlp is None:
            x = x + swiglu(
                h, *(parts[f"{part}_proj_weight"] for part in ("gate", "up", "down"))
            )
        else:
            x = x + mlp(h.reshape(-1, h.shape[-1]), parts).reshape(h.shape)
    head = (
        w["embed_tokens_weight"].T
        if config.tie_word_embeddings
        else w["lm_head_weight"]
    )
    return rms_norm(x, w["norm_weight"], eps) @ head


def gated_delta(
    projections: np.ndarray,
    conv: np.ndarray,
    decay_log: np.ndarray,
    decay_bias: np.ndarray,
    *,
    key_heads: int,
    key_dim: int,
    value_dim: int,
    updates: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`obelisk.graph.ops.gated_delta` for all tokens of one sequence, one row each.

    Returns:
        The results, and the state after the last token.
    """
    heads, length = len(decay_log), len(projections)
    mixed, stored, forgotten = np.split(
        projections, [len(conv), len(conv) + updates * heads], axis=1
    )
    before = np.zeros((conv.shape[1] - 1, len(conv)))
    windows = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([before, mixed]), conv.shape[1], axis=0
    )
    x = (windows * conv).sum(-1)
    x = x / (1 + np.exp(-x))
    keys, values = np.split(x, [(updates + 1) * key_heads * key_dim], axis=1)
    keys = keys.reshape(length, updates + 1, key_heads, key_dim)
    keys = keys / np.sqrt((keys**2).sum(-1, keepdims=True) + eps)
    keys = keys.repeat(heads // key_heads, axis=2)
    values = values.reshape(length, updates, heads, value_dim)
    store = 1 / (1 + np.exp(-stored.reshape(length, updates, heads, 1)))
    decay = np.exp(-np.exp(decay_log) * np.logaddexp(0, forgotten + decay_bias))
    state = np.zeros((heads, value_dim, key_dim))
    results = []
    for (q, *ks), vs, ss, d in zip(keys, values, store, decay, strict=True):
        state = state * d[:, None, None]
        for k, v, s in zip(ks, vs, ss, strict=True):
            change = s * (v - np.einsum("hvk,hk->hv", state, k))
            state += np.einsum("hv,hk->hvk", change, k)
        results.append(np.einsum("hvk,hk->hv", state, q) / np.sqrt(key_dim))
    return np.stack(results).reshape(length, -1), state


def random_dory2(
    config: Dory2Config, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """A checkpoint with the names and layouts of NVIDIA, and random values."""
    dim, inner = config.hidden_size, config.loop_conditioning_hidden_size
    rank = config.loop_adapter_rank
    heads, updates = config.linear_num_value_heads, config.linear_num_householder
    query = config.linear_num_key_heads * config.linear_key_head_dim
    value = heads * config.linear_value_head_dim
    queries = config.num_attention_heads * config.head_dim
    # The shape of each projection, and whether it has a bias.
    projections = {
        "lm_head": (config.vocab_size, dim, False),
        "model.loop_conditioner.mlp.0": (inner, 2 * inner, True),
        "model.loop_conditioner.mlp.2": (inner, inner, True),
        "model.state_update.proj": (dim, dim, True),
        **{
            f"model.loop_seam.{part}": (dim, inner, True)
            for part in ("entry_gamma", "entry_beta", "exit_gate", "input_mix")
        },
    }
    mixers: dict[str, dict[str, tuple[int, int]]] = {
        "mlp": {
            "up": (config.intermediate_size, dim),
            "down": (dim, config.intermediate_size),
        },
        "full_attention": {
            "q": (queries, dim),
            "k": (config.kv_dim, dim),
            "v": (config.kv_dim, dim),
            "o": (dim, queries),
        },
        "linear_attention": {
            "q": (query, dim),
            "k": (updates * query, dim),
            "v": (updates * value, dim),
            "b": (updates * heads, dim),
            "a": (heads, dim),
            "z": (value, dim),
            "out": (dim, value),
        },
    }
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (config.vocab_size, dim),
        "model.norm_f.weight": (dim,),
        "model.loop_seam.entry_norm.weight": (dim,),
        "model.state_update.base_alpha_raw": (dim,),
    }
    for i, kind in enumerate(config.layer_types):
        layer = f"model.layers.{i}"
        shapes[f"{layer}.norm.weight"] = (dim,)
        for part, shape in mixers[kind].items():
            projections[f"{layer}.mixer.{part}_proj"] = (*shape, False)
        if kind == "linear_attention":
            shapes |= {
                f"{layer}.mixer.conv1d.weight": (
                    (updates + 1) * query + updates * value,
                    1,
                    config.linear_conv_kernel_dim,
                ),
                f"{layer}.mixer.A_log": (heads,),
                f"{layer}.mixer.dt_bias": (heads,),
                f"{layer}.mixer.norm.weight": (value,),
            }
        if i >= config.n_input_layers:
            of_loop = f"{layer}.loop_conditioning"
            projections |= {
                f"{of_loop}.{part}_head": (dim, inner, True)
                for part in ("gamma", "beta", "gate")
            }
            projections[f"{of_loop}.adapter_gate"] = (rank, inner, True)
            projections[f"{of_loop}.down_proj"] = (rank, dim, False)
            projections[f"{of_loop}.up_proj"] = (dim, rank, False)
    for name, (rows, columns, has_bias) in projections.items():
        shapes[f"{name}.weight"] = (rows, columns)
        if has_bias:
            shapes[f"{name}.bias"] = (rows,)

    def limits(name: str) -> tuple[float, float]:
        if "norm" in name:
            return 0.5, 1.5
        if name.endswith("weight") and "conv1d" not in name:
            return -0.1, 0.1
        # A gate far from 1, or a large shift, would leave little of the layers.
        return (-0.3, 0.3) if name.endswith("bias") else (-1.0, 1.0)

    return {
        name: to_bf16(rng.uniform(*limits(name), shape))
        for name, shape in shapes.items()
    }


def dory2_logits(
    config: Dory2Config, checkpoint: Mapping[str, np.ndarray], tokens: np.ndarray
) -> np.ndarray:
    """The logits after every token of ``tokens [length]``, computed all at once.

    ``checkpoint`` has the arrays with the names and layouts of NVIDIA, so that this also checks how
    they are converted.
    """

    def get(name: str) -> np.ndarray:
        return from_bf16(np.asarray(checkpoint[name]))

    def linear(name: str, x: np.ndarray) -> np.ndarray:
        y = x @ get(f"{name}.weight").T
        return y + get(f"{name}.bias") if f"{name}.bias" in checkpoint else y

    def silu(x: np.ndarray) -> np.ndarray:
        return x * sigmoid(x)

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    def norm(name: str, x: np.ndarray) -> np.ndarray:
        return rms_norm(x, get(f"{name}.weight"), config.rms_norm_eps)

    def waves(value: float) -> np.ndarray:
        half = config.loop_conditioning_hidden_size // 2
        angles = value * np.exp(-np.log(100.0) * np.arange(half) / half) * 100.0
        return np.concatenate([np.cos(angles), np.sin(angles)])

    def condition(progress: float) -> np.ndarray:
        budget = config.num_loops / config.loop_conditioning_max_loops
        x = np.concatenate([waves(progress), waves(budget)])
        mlp = "model.loop_conditioner.mlp"
        return linear(f"{mlp}.2", silu(linear(f"{mlp}.0", x)))

    def attention(name: str, x: np.ndarray) -> np.ndarray:
        q, k, v = (
            linear(f"{name}.{part}_proj", x).reshape(len(x), -1, config.head_dim)
            for part in "qkv"
        )
        shared = config.num_attention_heads // config.num_key_value_heads
        k, v = k.repeat(shared, axis=1), v.repeat(shared, axis=1)
        scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(config.head_dim)
        scores = np.where(np.tri(len(x), dtype=bool), scores, -np.inf)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        read = np.einsum("hqk,khd->qhd", scores, v).reshape(len(x), -1)
        return linear(f"{name}.o_proj", read)

    def recurrence(name: str, x: np.ndarray) -> np.ndarray:
        q, k, v, b, a, z = (linear(f"{name}.{part}_proj", x) for part in "qkvbaz")
        conv = get(f"{name}.conv1d.weight")[:, 0]
        # The filters are stored for the values, the keys and then the query.
        value_filters, key_filters, query_filters = np.split(
            conv, [v.shape[1], v.shape[1] + k.shape[1]]
        )
        read, _ = gated_delta(
            np.concatenate([q, k, v, b, a], axis=1),
            np.concatenate([query_filters, key_filters, value_filters]),
            get(f"{name}.A_log"),
            get(f"{name}.dt_bias"),
            key_heads=config.linear_num_key_heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
            updates=config.linear_num_householder,
            eps=1e-6,
        )
        groups = (read * silu(z)).reshape(len(x), config.linear_num_key_heads, -1)
        mean = (groups**2).mean(-1, keepdims=True)
        normalized = (groups / np.sqrt(mean + config.rms_norm_eps)).reshape(z.shape)
        return linear(f"{name}.out_proj", normalized * get(f"{name}.norm.weight"))

    def layer(i: int, x: np.ndarray, c: np.ndarray | None) -> np.ndarray:
        name = f"model.layers.{i}"
        y, gate = norm(f"{name}.norm", x), np.float64(1)
        if c is not None:
            of_loop = f"{name}.loop_conditioning"
            y = (1 + linear(f"{of_loop}.gamma_head", c)) * y
            y = y + linear(f"{of_loop}.beta_head", c)
            inner = linear(f"{of_loop}.down_proj", y)
            inner = linear(f"{of_loop}.adapter_gate", c) * inner
            y = y + linear(f"{of_loop}.up_proj", inner)
            gate = 1 + linear(f"{of_loop}.gate_head", c)
        kind = config.layer_types[i]
        if kind == "mlp":
            hidden = np.maximum(linear(f"{name}.mixer.up_proj", y), 0) ** 2
            return x + gate * linear(f"{name}.mixer.down_proj", hidden)
        mixer = attention if kind == "full_attention" else recurrence
        return x + gate * mixer(f"{name}.mixer", y)

    state = get("model.embed_tokens.weight")[tokens]
    for i in range(config.n_input_layers):
        state = layer(i, state, None)
    first = state
    seam = "model.loop_seam"
    for loop in range(config.num_loops):
        c = condition((loop + 1) / config.num_loops)
        x = begin = state + first
        if loop > 0:
            x = (1 + linear(f"{seam}.entry_gamma", c)) * norm(
                f"{seam}.entry_norm", begin
            )
            x = x + linear(f"{seam}.entry_beta", c)
            x = x + linear(f"{seam}.input_mix", c) * first
        for i in config.recurrent_layers:
            x = layer(i, x, c)
        moved = sigmoid(linear("model.state_update.proj", begin))
        moved *= np.logaddexp(0, get("model.state_update.base_alpha_raw"))
        new = state + moved * (x - state)
        gate = (loop == 0) + linear(f"{seam}.exit_gate", c)
        state = state + gate * (new - state)
    for i in config.output_layers:
        state = layer(i, state, condition(1.0))
    return linear("lm_head", norm("model.norm_f", state))
