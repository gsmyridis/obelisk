"""What dense causal language models share: Llama 3 and models that vary it, such as Qwen3.

- :mod:`.model_config`: the hyperparameters.
- :mod:`.decoder`: the model, built from :mod:`obelisk.nn`, decoding one token at a time.
- :mod:`.weight_adapters`: turns a HuggingFace checkpoint into the inputs of the model's
  graph.
"""

from .decoder import DecoderForCausalLM, TokenMixer
from .model_config import DecoderConfig

__all__ = ["DecoderConfig", "DecoderForCausalLM", "TokenMixer"]
