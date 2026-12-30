"""How language models are traced: for one decode step, or for a chunk of a prompt."""

from __future__ import annotations

from obelisk.dtype import DType
from obelisk.graph import DimLike, Graph, TensorType
from obelisk.nn import Module
from obelisk.tensor import Tensor

from .model_config import DecoderConfig


class CausalLM(Module[..., Tensor]):
    """A model that reads tokens and predicts the next one.

    Trace it with :meth:`trace_decode`, which knows the types of its inputs. A subclass says what
    these are in :meth:`_input_types`.
    """

    config: DecoderConfig
    """The hyperparameters of the model."""

    def trace_decode(
        self,
        *,
        batch_size: DimLike = 1,
        max_seq_len: DimLike | None = None,
        name: str | None = None,
    ) -> Graph:
        """Traces one decode step into a graph.

        Args:
            batch_size: The number of sequences.
            max_seq_len: The number of positions that the KV caches hold. Defaults to
                ``config.max_position_embeddings``.
            name: The name of the graph, which the generated functions are named after.
                Defaults to that of the architecture.

        Returns:
            The graph. Its inputs are the arguments of :meth:`forward`, and then the
            parameters.
        """
        sequences = [] if batch_size == 1 else [batch_size]
        length = max_seq_len or self.config.max_position_embeddings
        types = self._input_types(batch_size, sequences, length)
        return self.trace(*types, name=name or self.config.architecture)

    def trace_prefill(
        self,
        *,
        chunk_size: int,
        batch_size: int = 1,
        max_seq_len: DimLike | None = None,
        name: str | None = None,
    ) -> Graph:
        """Traces a graph that reads up to ``chunk_size`` tokens of each prompt at once.

        Its inputs have the names of those of :meth:`trace_decode`, so that both can share the
        weights and the KV caches. The tokens of a prompt are consecutive rows, and those of the
        next one follow. A chunk with fewer tokens is filled up with copies of its last token at
        the same position.

        Args:
            chunk_size: The number of tokens of each prompt.
            batch_size: The number of prompts.
            max_seq_len: The number of positions that the KV caches hold. Defaults to
                ``config.max_position_embeddings``.
            name: The name of the graph. Defaults to that of the architecture and ``_prefill``.

        Returns:
            The graph. Its results are the tokens after those that ``last`` names.
        """
        last = TensorType(DType.int32, [batch_size], self.device)
        sequences: list[DimLike] = [] if batch_size == 1 else [batch_size]
        length = max_seq_len or self.config.max_position_embeddings
        types = self._input_types(batch_size * chunk_size, sequences, length)
        name = name or f"{self.config.architecture}_prefill"
        return self.trace(*types, name=name, last=last)

    def _input_types(
        self, rows: DimLike, sequences: list[DimLike], max_seq_len: DimLike
    ) -> list[TensorType]:
        """The types of the positional arguments of ``forward``, for ``rows`` tokens and states with
        the leading dimensions ``sequences``."""
        raise NotImplementedError
