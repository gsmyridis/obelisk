"""Llama 3: dense causal language models. Llama 3.2 has text-only ones of 1B and 3B."""

from .llama3 import Llama3ForCausalLM
from .model_config import Llama3Config

__all__ = ["Llama3Config", "Llama3ForCausalLM"]
