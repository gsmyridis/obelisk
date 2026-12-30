"""A causal language model, as one decode step."""

from __future__ import annotations

from collections.abc import Sequence

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, Graph, TensorType
from obelisk.nn import Embedding, Linear, Module, ModuleList, RMSNorm, SwiGLU
from obelisk.tensor import Tensor

from .model_config import DecoderConfig


class TokenMixer(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """The part of a decoder layer that tells a token about those before it.

    That is attention, or a recurrence.

    ``forward`` takes the new tokens, two states that it updates in place, the two tables of
    :func:`obelisk.nn.rope_tables`, and the positions of the tokens.
    """

    def state_types(
        self, sequences: Sequence[DimLike], max_seq_len: DimLike
    ) -> tuple[TensorType, TensorType]:
        """The types of the two states.

        Args:
            sequences: The leading dimensions: the number of sequences, or none for a single one.
            max_seq_len: The largest number of tokens in a sequence.
        """
        raise NotImplementedError


class DecoderAttention(TokenMixer):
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

    gate_proj: Linear | None
    """The projection to a gate for each element of all heads, or ``None`` without
    ``attention_gate``."""

    sinks: Tensor | None
    """The score of each query head for attending to nothing, or ``None`` without
    ``attention_sinks``."""

    def __init__(self, config: DecoderConfig, *, sliding_window: int | None) -> None:
        self.config = config
        self.sliding_window = sliding_window
        bias = config.attention_bias
        self.qkv_proj = Linear(
            config.hidden_size,
            config.qkv_dim,
            weight_dtype=config.weight_dtype,
            bias=bias,
        )
        self.o_proj = Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            weight_dtype=config.weight_dtype,
            bias=bias,
        )
        self.gate_proj = None
        if config.attention_gate:
            self.gate_proj = Linear(
                config.hidden_size,
                config.num_attention_heads * config.head_dim,
                weight_dtype=config.weight_dtype,
                bias=bias,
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
        if self.gate_proj is not None:
            heads = heads * F.sigmoid(self.gate_proj(x))
        return self.o_proj(heads)

    def state_types(
        self, sequences: Sequence[DimLike], max_seq_len: DimLike
    ) -> tuple[TensorType, TensorType]:
        """The types of the key cache and of the value cache."""
        shape = [*sequences, max_seq_len, self.config.kv_dim]
        cache = TensorType(self.dtype, shape, self.device)
        return cache, cache


class DecoderLayer(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """Attention and a feed-forward layer, each on normalized input and added to it.

    Args:
        config: The hyperparameters of the model.
        mixer: The attention layer, or what the model has in its place.
        mlp: The feed-forward layer.
    """

    input_layernorm: RMSNorm
    """The normalization before attention."""

    self_attn: TokenMixer
    """The attention layer, or what the model has in its place."""

    post_attention_layernorm: RMSNorm
    """The normalization before the feed-forward layer."""

    mlp: Module[[Tensor], Tensor]
    """The feed-forward layer."""

    def __init__(
        self,
        config: DecoderConfig,
        mixer: TokenMixer,
        mlp: Module[[Tensor], Tensor],
    ) -> None:
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = mixer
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
    """The projection to logits, or ``None`` if it is the transposed embedding. Tied weights
    of a ``weight_dtype`` are stored twice, because the embedding has the type of the other
    parameters."""

    def __init__(self, config: DecoderConfig, *, return_logits: bool = False) -> None:
        self.config = config
        self.return_logits = return_logits
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList(
            DecoderLayer(config, self.make_mixer(i), self.make_mlp())
            for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None
        if not config.tie_word_embeddings or config.weight_dtype is not None:
            self.lm_head = Linear(
                config.hidden_size, config.vocab_size, weight_dtype=config.weight_dtype
            )

    def make_mixer(self, layer: int) -> TokenMixer:
        """Returns a new attention layer for decoder layer ``layer``."""
        window = self.config.attention_window(layer)
        return DecoderAttention(self.config, sliding_window=window)

    def make_mlp(self) -> Module[[Tensor], Tensor]:
        """Returns a new feed-forward layer for one decoder layer."""
        config = self.config
        return SwiGLU(
            config.hidden_size,
            config.intermediate_size,
            weight_dtype=config.weight_dtype,
        )

    def forward(
        self,
        token_ids: Tensor,
        pos: Tensor,
        cos: Tensor,
        sin: Tensor,
        *kv_caches: Tensor,
        last: Tensor | None = None,
    ) -> Tensor:
        """Runs one decode step, or reads a chunk of a prompt.

        Args:
            token_ids: The current token of each sequence, of shape ``[batch]``.
            pos: The position of each of those tokens, of shape ``[batch]``.
            cos: The first table of :func:`obelisk.nn.rope_tables`.
            sin: The second one.
            *kv_caches: The two states of each layer in turn, which are the key cache and the value
                cache if it has attention. They are updated in place.
            last: For a chunk, which has several tokens of each sequence: the row of the last token
                of each, of shape ``[batch]``. Only these get a prediction.

        Returns:
            The most likely next token of each sequence, of shape ``[batch]``, or the
            logits of all, of shape ``[batch, vocab_size]``.
        """
        x = self.embed_tokens(token_ids)
        k_caches, v_caches = kv_caches[::2], kv_caches[1::2]
        for layer, k, v in zip(self.layers, k_caches, v_caches, strict=True):
            x = layer(x, k, v, cos, sin, pos)
        if last is not None:
            x = F.gather(x, last)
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
        sequences = [] if batch_size == 1 else [batch_size]
        types = self._input_types(batch_size, sequences, max_seq_len)
        return self.trace(*types, name=name or self.config.architecture)

    def trace_prefill(
        self,
        *,
        chunk_size: int,
        batch_size: int = 1,
        max_seq_len: DimLike | None = None,
        name: str | None = None,
    ) -> Graph:
        """Traces a graph that reads up to ``chunk_size`` tokens of each prompt at once.

        Its inputs have the names of those of :meth:`trace_decode`, so that both can share the
        weights and the KV caches. The tokens of a prompt are consecutive rows, and those of the
        next one follow. A chunk with fewer tokens is filled up with copies of its last token at
        the same position.

        Args:
            chunk_size: The number of tokens of each prompt.
            batch_size: The number of prompts.
            max_seq_len: The number of positions that the KV caches hold. Defaults to
                ``config.max_position_embeddings``.
            name: The name of the graph. Defaults to that of the architecture and ``_prefill``.

        Returns:
            The graph. Its results are the tokens after those that ``last`` names.
        """
        last = TensorType(DType.int32, [batch_size], self.device)
        sequences: list[DimLike] = [] if batch_size == 1 else [batch_size]
        types = self._input_types(batch_size * chunk_size, sequences, max_seq_len)
        name = name or f"{self.config.architecture}_prefill"
        return self.trace(*types, name=name, last=last)

    def _input_types(
        self,
        rows: DimLike,
        sequences: list[DimLike],
        max_seq_len: DimLike | None,
    ) -> list[TensorType]:
        """The types of the positional arguments of :meth:`forward`, for ``rows`` tokens and
        states with the leading dimensions ``sequences``."""
        if max_seq_len is None:
            max_seq_len = self.config.max_position_embeddings
        device = self.device
        per_token = TensorType(DType.int32, [rows], device)
        table = TensorType(
            DType.float32, [max_seq_len, self.config.head_dim // 2], device
        )
        states = [
            state
            for layer in self.layers
            for state in layer.self_attn.state_types(sequences, max_seq_len)
        ]
        return [per_token, per_token, table, table, *states]
