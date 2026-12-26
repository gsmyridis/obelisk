"""The Qwen3 model, as one decode step."""

from __future__ import annotations

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, Graph, TensorType
from obelisk.nn import Embedding, Linear, Module, ModuleList, RMSNorm, SwiGLU
from obelisk.tensor import Tensor

from .model_config import Qwen3Config


class Qwen3Attention(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """Grouped-query attention of one new token per sequence to all tokens before it.

    Queries, keys and values come from a single projection, so that they are one matrix
    product. Checkpoints store three: see :mod:`.weight_adapters`.

    Args:
        config: The hyperparameters of the model.
    """

    config: Qwen3Config
    """The hyperparameters of the model."""

    qkv_proj: Linear
    """The projection to queries, keys and values, packed in that order."""

    q_norm: RMSNorm | None
    """The normalization of each query head, or ``None`` without ``qk_norm``."""

    k_norm: RMSNorm | None
    """The normalization of each key head, or ``None`` without ``qk_norm``."""

    o_proj: Linear
    """The projection of all heads back to ``hidden_size``."""

    def __init__(self, config: Qwen3Config) -> None:
        self.config = config
        self.qkv_proj = Linear(config.hidden_size, config.qkv_dim)
        self.o_proj = Linear(
            config.num_attention_heads * config.head_dim, config.hidden_size
        )
        self.q_norm = self.k_norm = None
        if config.qk_norm:
            self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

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

        See :func:`obelisk.graph.ops.attention` for the arguments after ``x``.
        """
        heads = F.attention(
            self.qkv_proj(x),
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            num_heads=self.config.num_attention_heads,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            rms_norm_eps=self.config.rms_norm_eps,
            # The op normalizes the heads itself: it is the one that unpacks them.
            q_norm=None if self.q_norm is None else self.q_norm.weight,
            k_norm=None if self.k_norm is None else self.k_norm.weight,
        )
        return self.o_proj(heads)


class Qwen3DecoderLayer(
    Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]
):
    """Attention and a feed-forward layer, each on normalized input and added to it.

    Args:
        config: The hyperparameters of the model.
    """

    input_layernorm: RMSNorm
    """The normalization before attention."""

    self_attn: Qwen3Attention
    """The attention layer."""

    post_attention_layernorm: RMSNorm
    """The normalization before the feed-forward layer."""

    mlp: SwiGLU
    """The feed-forward layer."""

    def __init__(self, config: Qwen3Config) -> None:
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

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


class Qwen3ForCausalLM(Module[..., Tensor]):
    """A Qwen3 model that reads one token per sequence and predicts the next.

    Trace it with :meth:`trace_decode`, which knows the types of its inputs:

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(Qwen3Config.qwen3_1_7b())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]

    Args:
        config: The hyperparameters of the model.
        return_logits: Whether to return the logits of the next token instead of the most
            likely one.
    """

    config: Qwen3Config
    """The hyperparameters of the model."""

    return_logits: bool
    """Whether the result is the logits rather than the most likely token."""

    embed_tokens: Embedding
    """The vector of each token of the vocabulary."""

    layers: ModuleList[Qwen3DecoderLayer]
    """The decoder layers."""

    norm: RMSNorm
    """The normalization before the LM head."""

    lm_head: Linear | None
    """The projection to logits, or ``None`` if it is the transposed embedding."""

    def __init__(self, config: Qwen3Config, *, return_logits: bool = False) -> None:
        self.config = config
        self.return_logits = return_logits
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList(
            Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None
        if not config.tie_word_embeddings:
            self.lm_head = Linear(config.hidden_size, config.vocab_size)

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
        name: str = "qwen3",
    ) -> Graph:
        """Traces one decode step into a graph.

        Args:
            batch_size: The number of sequences.
            max_seq_len: The number of positions that the KV caches hold. Defaults to
                ``config.max_position_embeddings``.
            name: The name of the graph, which the generated functions are named after.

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
        return self.trace(per_sequence, per_sequence, table, table, *caches, name=name)
