"""Qwen3 decode architecture (also supports Llama-3 when ``qk_norm=False``)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import functional as F
from ..dtype import DType
from ..graph import DimLike, Graph, TensorType
from ..tensor import Tensor
from .embedding import Embedding
from .linear import Linear
from .mlp import SwiGLU
from .module import Module
from .norm import RMSNorm
from .sequential import ModuleList


@dataclass(frozen=True, slots=True)
class Qwen3Config:
    """Hyperparameters of a dense Qwen3 (or Llama-3) causal language model."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    qk_norm: bool = True
    max_position_embeddings: int = 4096

    @property
    def qkv_dim(self) -> int:
        """Column width of the packed QKV projection."""
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim

    @property
    def kv_dim(self) -> int:
        """Column width of one KV-cache tensor (``num_key_value_heads * head_dim``)."""
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def qwen3_1_7b(cls) -> Qwen3Config:
        """Configuration of ``Qwen/Qwen3-1.7B``."""
        return cls(
            hidden_size=2048,
            intermediate_size=6144,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            tie_word_embeddings=True,
            qk_norm=True,
        )

    @classmethod
    def qwen3_8b(cls) -> Qwen3Config:
        """Configuration of ``Qwen/Qwen3-8B``."""
        return cls(
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            tie_word_embeddings=False,
            qk_norm=True,
        )


def rope_tables(
    max_seq_len: int, head_dim: int, theta: float = 1_000_000.0
) -> tuple[list[float], list[float]]:
    """Computes flat row-major ``(cos, sin)`` tables of shape ``[max_seq_len, head_dim // 2]``."""
    half = head_dim // 2
    inv_freq = [1.0 / (theta ** (2.0 * i / head_dim)) for i in range(half)]
    cos: list[float] = []
    sin: list[float] = []
    for pos in range(max_seq_len):
        for f in inv_freq:
            angle = pos * f
            cos.append(math.cos(angle))
            sin.append(math.sin(angle))
    return cos, sin


class Qwen3Attention(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """Grouped-query decode attention with packed QKV projection, optional QK-Norm,
    RoPE, KV-cache append, and output projection.
    """

    config: Qwen3Config
    qkv_proj: Linear
    o_proj: Linear
    q_norm: RMSNorm | None
    k_norm: RMSNorm | None

    def __init__(self, config: Qwen3Config) -> None:
        self.config = config
        self.qkv_proj = Linear(config.hidden_size, config.qkv_dim)
        self.o_proj = Linear(config.num_attention_heads * config.head_dim, config.hidden_size)
        if config.qk_norm:
            self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        cos: Tensor,
        sin: Tensor,
        pos: Tensor,
    ) -> Tensor:
        qkv = self.qkv_proj(x)
        attn_out = F.attention(
            qkv,
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            num_heads=self.config.num_attention_heads,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            rms_norm_eps=self.config.rms_norm_eps,
            q_norm=None if self.q_norm is None else self.q_norm.weight,
            k_norm=None if self.k_norm is None else self.k_norm.weight,
        )
        return self.o_proj(attn_out)


class Qwen3DecoderLayer(Module[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]):
    """One Qwen3 transformer decoder layer: pre-norm attention + pre-norm SwiGLU MLP."""

    input_layernorm: RMSNorm
    self_attn: Qwen3Attention
    post_attention_layernorm: RMSNorm
    mlp: SwiGLU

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
        x = x + self.self_attn(self.input_layernorm(x), k_cache, v_cache, cos, sin, pos)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3ForCausalLM(Module[..., Tensor]):
    """Full Qwen3 single-step decode model: Embedding -> L DecoderLayers -> RMSNorm ->
    LM head (tied or untied) -> greedy argmax (or raw logits).

    For ``B = 1`` decode, trace with :meth:`trace_decode`:

    .. code-block:: python

        from obelisk.nn import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(Qwen3Config.qwen3_1_7b())
        graph = model.trace_decode(max_seq_len=4096)
    """

    config: Qwen3Config
    embed_tokens: Embedding
    layers: ModuleList[Qwen3DecoderLayer]
    norm: RMSNorm
    lm_head: Linear | None
    return_logits: bool

    def __init__(self, config: Qwen3Config, *, return_logits: bool = False) -> None:
        self.config = config
        self.return_logits = return_logits
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList(
            [Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else Linear(config.hidden_size, config.vocab_size)
        )

    def forward(
        self,
        token_ids: Tensor,
        pos: Tensor,
        cos: Tensor,
        sin: Tensor,
        *kv_caches: Tensor,
    ) -> Tensor:
        expected = 2 * len(self.layers)
        if len(kv_caches) != expected:
            raise ValueError(
                f"expected {expected} KV-cache tensors (k, v per layer), got {len(kv_caches)}"
            )
        x = self.embed_tokens(token_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * i], kv_caches[2 * i + 1], cos, sin, pos)
        h = self.norm(x)
        if self.lm_head is None:
            logits = F.matmul(h, F.transpose(self.embed_tokens.weight, (1, 0)))
        else:
            logits = self.lm_head(h)
        if self.return_logits:
            return logits
        return F.argmax(logits)

    def trace_decode(
        self,
        *,
        batch_size: DimLike = 1,
        max_seq_len: DimLike | None = None,
        name: str = "qwen3",
    ) -> Graph:
        """Traces a decode step for ``batch_size`` (defaults to ``1``) and ``max_seq_len``."""
        s_max = (
            self.config.max_position_embeddings
            if max_seq_len is None
            else max_seq_len
        )
        dtype, dev = self.dtype, self.device
        token_ids_ty = TensorType(DType.int32, [batch_size], device=dev)
        pos_ty = TensorType(DType.int32, [batch_size], device=dev)
        rope_ty = TensorType(DType.float32, [s_max, self.config.head_dim // 2], device=dev)
        kv_shape: list[DimLike] = (
            [s_max, self.config.kv_dim]
            if batch_size == 1
            else [batch_size, s_max, self.config.kv_dim]
        )
        kv_ty = TensorType(dtype, kv_shape, device=dev)
        kv_types = [kv_ty] * (2 * self.config.num_hidden_layers)
        return self.trace(token_ids_ty, pos_ty, rope_ty, rope_ty, *kv_types, name=name)
