"""Embedding lookup layer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .. import functional as F
from ..graph import Dim, DimLike
from ..tensor import Tensor
from .module import Module


class Embedding(Module[[Tensor], Tensor]):
    """A table with a learned vector for each token, or for any other index.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import TensorType
        from obelisk.nn import Embedding

        embedding = Embedding(151936, 2048)
        token_ids = TensorType(DType.int32, [4], device=embedding.device)
        graph = embedding.trace(token_ids)
        assert graph.outputs[0].shape == [4, 2048]

    Args:
        num_embeddings: The number of vectors.
        embedding_dim: The size of each vector.
    """

    weight: Tensor
    """The vectors, one per row, of shape ``[num_embeddings, embedding_dim]``."""

    def __init__(self, num_embeddings: DimLike, embedding_dim: DimLike) -> None:
        self.weight = Tensor.declare([num_embeddings, embedding_dim])

    @property
    def num_embeddings(self) -> Dim:
        """The number of vectors."""
        return self.weight.shape[0]

    @property
    def embedding_dim(self) -> Dim:
        """The size of each vector."""
        return self.weight.shape[1]

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the arguments of the constructor."""
        yield "num_embeddings", self.num_embeddings
        yield "embedding_dim", self.embedding_dim

    def forward(self, token_ids: Tensor) -> Tensor:
        """Returns the vector of each of ``token_ids``, one per row."""
        return F.gather(self.weight, token_ids)
