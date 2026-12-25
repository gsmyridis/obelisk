"""Embedding lookup layer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .. import functional as F
from ..graph import Dim, DimLike
from ..tensor import Tensor
from .module import Module


class Embedding(Module[[Tensor], Tensor]):
    """A lookup table of shape ``[num_embeddings, embedding_dim]``.

    Given 1D integer token IDs of shape ``[B]``, returns the corresponding rows
    of shape ``[B, embedding_dim]``.
    """

    weight: Tensor
    """The embedding table, of shape ``[num_embeddings, embedding_dim]``."""

    def __init__(self, num_embeddings: DimLike, embedding_dim: DimLike) -> None:
        self.weight = Tensor.declare([num_embeddings, embedding_dim])

    @property
    def num_embeddings(self) -> Dim:
        return self.weight.shape[0]

    @property
    def embedding_dim(self) -> Dim:
        return self.weight.shape[1]

    def __rich_repr__(self) -> Iterable[Any]:
        yield "num_embeddings", self.num_embeddings
        yield "embedding_dim", self.embedding_dim

    def forward(self, token_ids: Tensor) -> Tensor:
        """Looks up rows of :attr:`weight` at ``token_ids``."""
        return F.gather(self.weight, token_ids)
