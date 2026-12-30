"""The Qwen3.5 model."""

from __future__ import annotations

from ..decoder_common import DecoderForCausalLM, GatedDeltaNet, TokenMixer
from .model_config import Qwen3_5Config


class Qwen3_5ForCausalLM(DecoderForCausalLM):
    """A Qwen3.5 language model that reads one token per sequence and predicts the next.

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM(Qwen3_5Config.qwen3_8_27b_4bit())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """

    config: Qwen3_5Config
    """The hyperparameters of the model."""

    def make_mixer(self, layer: int) -> TokenMixer:
        """Returns a recurrence for the layers that have one, and attention for the others."""
        if self.config.layer_types[layer] == "linear_attention":
            return GatedDeltaNet(self.config)
        return super().make_mixer(layer)
