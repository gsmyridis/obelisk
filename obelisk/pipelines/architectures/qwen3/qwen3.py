"""The Qwen3 model."""

from __future__ import annotations

from ..decoder_common import DecoderForCausalLM


class Qwen3ForCausalLM(DecoderForCausalLM):
    """A Qwen3 model that reads one token per sequence and predicts the next.

    .. code-block:: python

        from obelisk.pipelines.architectures.qwen3 import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(Qwen3Config.qwen3_1_7b())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """
