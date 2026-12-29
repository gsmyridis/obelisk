"""A causal language model, as one decode step."""

from __future__ import annotations

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, Graph, TensorType
from obelisk.nn import Embedding, Linear, Module, ModuleList, RMSNorm, SwiGLU
from obelisk.tensor import Tensor

from .model_config import DecoderConfig


class DecoderAttention(
    Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]
):
    """Grouped-query attention of one new token per sequence to all tokens before it.

    Queries, keys and values come from a single projection, so that they are one matrix
    product. Checkpoints store three: see :mod:`.weight_adapters`.

    Args:
        config: The hyperparameters of the model.
        sliding_window: How many tokens a query attends to at most, or ``None`` for all.
    """

    config: DecoderConfig
    """The hyperparameters of the model."""

    sliding_window: int | None
    """How many tokens a query attends to at most, or ``None`` for all."""

    qkv_proj: Linear
    """The projection to queries, keys and values, packed in that order."""

    q_norm: RMSNorm | None
    """The normalization of each query head, or ``None`` without ``qk_norm``."""

    k_norm: RMSNorm | None
    """The normalization of each key head, or ``None`` without ``qk_norm``."""

    o_proj: Linear
    """The projection of all heads back to ``hidden_size``."""

    sinks: Tensor | None
    """The score of each query head for attending to nothing, or ``None`` without
    ``attention_sinks``."""

    def __init__(self, config: DecoderConfig, *, sliding_window: int | None) -> None:
        self.config = config
        self.sliding_window = sliding_window
        bias = config.attention_bias
        self.qkv_proj = Linear(config.hidden_size, config.qkv_dim, bias=bias)
        self.o_proj = Linear(
            config.num_attention_heads * config.head_dim, config.hidden_size, bias=bias
        )
        self.sinks = None
        if config.attention_sinks:
            self.sinks = Tensor.declare([config.num_attention_heads])
        self.q_norm = self.k_norm = None
        if config.qk_norm:
            # In float32 the rotation that follows rounds the result, and only once.
            self.q_norm, self.k_norm = (
                RMSNorm(config.head_dim, config.rms_norm_eps, out_dtype=DType.float32)
                for _ in range(2)
            )

    def forward(
        self,
        x: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        cos: Tensor,
        sin: Tensor,
        pos: Tensor,
    ) -> Tensor:
        """Returns what each token gathers from the ones before it, and updates the caches.

        Args:
            x: The representation of each new token, of shape ``[batch, hidden_size]``.
            k_cache: The rotated keys of the tokens so far. See
                :func:`obelisk.graph.ops.cache_append`.
            v_cache: The values of the tokens so far.
            cos: The first table of :func:`obelisk.nn.rope_tables`.
            sin: The second one.
            pos: The position of each new token, of shape ``[batch]``.
        """
        config = self.config
        batch = x.shape[0]
        q_dim = config.num_attention_heads * config.head_dim
        qkv = self.qkv_proj(x)
        q, k, v = F.split(qkv, [q_dim, config.kv_dim, config.kv_dim])
        q = F.reshape(q, [batch, config.num_attention_heads, config.head_dim])
        k = F.reshape(k, [batch, config.num_key_value_heads, config.head_dim])
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = F.rope(q, cos, sin, pos, out_dtype=qkv.dtype)
        k = F.rope(k, cos, sin, pos, out_dtype=qkv.dtype)
        k_cache = F.cache_append(k_cache, F.reshape(k, [batch, config.kv_dim]), pos)
        v_cache = F.cache_append(v_cache, v, pos)
        heads = F.attention(
            q,
            k_cache,
            v_cache,
            pos,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
        )
        return self.o_proj(heads)


class DecoderLayer(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """Attention and a feed-forward layer, each on normalized input and added to it.

    Args:
        config: The hyperparameters of the model.
        mlp: The feed-forward layer.
        sliding_window: How many tokens a query attends to at most, or ``None`` for all.
    """

    input_layernorm: RMSNorm
    """The normalization before attention."""

    self_attn: DecoderAttention
    """The attention layer."""

    post_attention_layernorm: RMSNorm
    """The normalization before the feed-forward layer."""

    mlp: Module[[Tensor], Tensor]
    """The feed-forward layer."""

    def __init__(
        self,
        config: DecoderConfig,
        mlp: Module[[Tensor], Tensor],
        *,
        sliding_window: int | None,
    ) -> None:
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = DecoderAttention(config, sliding_window=sliding_window)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = mlp

    def forward(
        self,
        x: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        cos: Tensor,
        sin: Tensor,
        pos: Tensor,
    ) -> Tensor:
        """Returns the next representation of each token, of the same type as ``x``."""
        x = x + self.self_attn(self.input_layernorm(x), k_cache, v_cache, cos, sin, pos)
        return x + self.mlp(self.post_attention_layernorm(x))


class DecoderForCausalLM(Module[..., Tensor]):
    """A model that reads one token per sequence and predicts the next.

    Each architecture has a subclass with its name. What differs is in its config, or in a
    method that the subclass overrides.

    Trace it with :meth:`trace_decode`, which knows the types of its inputs.

    Args:
        config: The hyperparameters of the model.
        return_logits: Whether to return the logits of the next token instead of the most
            likely one.
    """

    config: DecoderConfig
    """The hyperparameters of the model."""

    return_logits: bool
    """Whether the result is the logits rather than the most likely token."""

    embed_tokens: Embedding
    """The vector of each token of the vocabulary."""

    layers: ModuleList[DecoderLayer]
    """The decoder layers."""

    norm: RMSNorm
    """The normalization before the LM head."""

    lm_head: Linear | None
    """The projection to logits, or ``None`` if it is the transposed embedding."""

    def __init__(self, config: DecoderConfig, *, return_logits: bool = False) -> None:
        self.config = config
        self.return_logits = return_logits
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList(
            DecoderLayer(
                config, self.make_mlp(), sliding_window=config.attention_window(i)
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None
        if not config.tie_word_embeddings:
            self.lm_head = Linear(config.hidden_size, config.vocab_size)

    def make_mlp(self) -> Module[[Tensor], Tensor]:
        """Returns a new feed-forward layer for one decoder layer."""
        return SwiGLU(self.config.hidden_size, self.config.intermediate_size)

    def forward(
        self,
        token_ids: Tensor,
        pos: Tensor,
        cos: Tensor,
        sin: Tensor,
        *kv_caches: Tensor,
    ) -> Tensor:
        """Runs one decode step.

        Args:
            token_ids: The current token of each sequence, of shape ``[batch]``.
            pos: The position of each of those tokens, of shape ``[batch]``.
            cos: The first table of :func:`obelisk.nn.rope_tables`.
            sin: The second one.
            *kv_caches: The key cache and the value cache of each layer in turn. They are
                updated in place.

        Returns:
            The most likely next token of each sequence, of shape ``[batch]``, or the
            logits of all, of shape ``[batch, vocab_size]``.
        """
        x = self.embed_tokens(token_ids)
        k_caches, v_caches = kv_caches[::2], kv_caches[1::2]
        for layer, k, v in zip(self.layers, k_caches, v_caches, strict=True):
            x = layer(x, k, v, cos, sin, pos)
        x = self.norm(x)
        logits = (
            x @ self.embed_tokens.weight.T if self.lm_head is None else self.lm_head(x)
        )
        return logits if self.return_logits else F.argmax(logits)

    def trace_decode(
        self,
        *,
        batch_size: DimLike = 1,
        max_seq_len: DimLike | None = None,
        name: str | None = None,
    ) -> Graph:
        """Traces one decode step into a graph.

        Args:
            batch_size: The number of sequences.
            max_seq_len: The number of positions that the KV caches hold. Defaults to
                ``config.max_position_embeddings``.
            name: The name of the graph, which the generated functions are named after.
                Defaults to that of the architecture.

        Returns:
            The graph. Its inputs are the arguments of :meth:`forward`, and then the
            parameters.
        """
        if max_seq_len is None:
            max_seq_len = self.config.max_position_embeddings
        cache_shape: list[DimLike] = [max_seq_len, self.config.kv_dim]
        if batch_size != 1:
            cache_shape.insert(0, batch_size)

        device = self.device
        per_sequence = TensorType(DType.int32, [batch_size], device)
        table = TensorType(
            DType.float32, [max_seq_len, self.config.head_dim // 2], device
        )
        cache = TensorType(self.dtype, cache_shape, device)
        caches = [cache] * (2 * self.config.num_hidden_layers)
        return self.trace(
            per_sequence,
            per_sequence,
            table,
            table,
            *caches,
            name=name or self.config.architecture,
        )
