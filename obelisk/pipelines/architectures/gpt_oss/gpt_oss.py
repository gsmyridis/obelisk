"""The GPT-OSS model."""

from __future__ import annotations

from obelisk.dtype import DType

from ..decoder_common import DecoderForCausalLM
from .model_config import GptOssConfig
from .moe import GptOssMixtureOfExperts


class GptOssForCausalLM(DecoderForCausalLM):
    """A GPT-OSS model that reads one token per sequence and predicts the next.

    The weights of the experts have 4 bits, as in the published checkpoints.

    .. code-block:: python

        from obelisk.pipelines.architectures.gpt_oss import GptOssConfig, GptOssForCausalLM

        model = GptOssForCausalLM(GptOssConfig.gpt_oss_20b())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """

    config: GptOssConfig
    """The hyperparameters of the model."""

    def make_mlp(self) -> GptOssMixtureOfExperts:
        """Returns a new mixture of experts for one decoder layer."""
        config = self.config
        return GptOssMixtureOfExperts(
            config.hidden_size,
            config.intermediate_size,
            num_experts=config.num_local_experts,
            experts_per_token=config.num_experts_per_tok,
            clamp=config.swiglu_limit,
            expert_dtype=DType.mxfp4,
        )
