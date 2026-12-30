"""Qwen3.5 and the later models with its architecture, such as Qwen3.8.

Most of their layers have a recurrence in place of attention."""

from .model_config import Qwen3_5Config
from .qwen3_5 import GatedDeltaNet, Qwen3_5ForCausalLM

__all__ = ["GatedDeltaNet", "Qwen3_5Config", "Qwen3_5ForCausalLM"]
