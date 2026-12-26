"""Qwen3: dense causal language models, decoding one token at a time.

With ``qk_norm=False`` the same model is Llama 3.
"""

from .model_config import Qwen3Config
from .qwen3 import Qwen3ForCausalLM

__all__ = ["Qwen3Config", "Qwen3ForCausalLM"]
