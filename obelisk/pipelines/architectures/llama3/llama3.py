"""The Llama 3 model."""

from __future__ import annotations

from ..decoder_common import DecoderForCausalLM


class Llama3ForCausalLM(DecoderForCausalLM):
    """A Llama 3 model that reads one token per sequence and predicts the next.

    .. code-block:: python

        from obelisk.pipelines.architectures.llama3 import Llama3Config, Llama3ForCausalLM

        model = Llama3ForCausalLM(Llama3Config.llama3_2_1b())
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]
    """
