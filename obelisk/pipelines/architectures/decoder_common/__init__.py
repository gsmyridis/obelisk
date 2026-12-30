"""What dense causal language models share: Llama 3 and models that vary it, such as Qwen3.

- :mod:`.model_config`: the hyperparameters.
- :mod:`.causal_lm`: how a model is traced.
- :mod:`.decoder`: the model, built from :mod:`obelisk.nn`, decoding one token at a time.
- :mod:`.gated_delta_net`: the recurrence that some models have in place of attention.
- :mod:`.weight_adapters`: turns a HuggingFace checkpoint into the inputs of the model's
  graph.
"""

from .causal_lm import CausalLM
from .decoder import DecoderAttention, DecoderForCausalLM, TokenMixer
from .gated_delta_net import GatedDeltaConfig, GatedDeltaNet
from .model_config import DecoderConfig

__all__ = [
    "CausalLM",
    "DecoderAttention",
    "DecoderConfig",
    "DecoderForCausalLM",
    "GatedDeltaConfig",
    "GatedDeltaNet",
    "TokenMixer",
]
