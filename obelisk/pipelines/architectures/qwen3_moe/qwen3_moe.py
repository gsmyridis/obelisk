"""The Qwen3 MoE model."""

from __future__ import annotations

from obelisk.nn import MixtureOfExperts

from ..decoder_common import DecoderForCausalLM
from .model_config import Qwen3MoeConfig


class Qwen3MoeForCausalLM(DecoderForCausalLM):
    """A Qwen3 MoE model that reads one token per sequence and predicts the next.

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

        model = Qwen3MoeForCausalLM(Qwen3MoeConfig.qwen3_30b_a3b_4bit())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """

    config: Qwen3MoeConfig
    """The hyperparameters of the model."""

    def make_mlp(self) -> MixtureOfExperts:
        """Returns a new mixture of experts for one decoder layer."""
        config = self.config
        return MixtureOfExperts(
            config.hidden_size,
            config.moe_intermediate_size,
            num_experts=config.num_experts,
            experts_per_token=config.num_experts_per_tok,
            expert_dtype=config.weight_dtype,
        )
