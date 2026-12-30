"""The Dory 2.0 model."""

from __future__ import annotations

from obelisk import functional as F
from obelisk.dtype import DType
from obelisk.graph import DimLike, TensorType
from obelisk.nn import Embedding, Linear, Module, ModuleList, RMSNorm
from obelisk.tensor import Tensor

from ..decoder_common import CausalLM, DecoderAttention, GatedDeltaNet, TokenMixer
from .model_config import Dory2Config


class GroupNorm(Module[[Tensor], Tensor]):
    """Root mean square normalization of groups of elements, each group on its own.

    Args:
        groups: The number of groups in a row.
        size: The number of elements of a group.
        eps: The number added to the mean of squares.
    """

    weight: Tensor
    """The learned scale of each element, of shape ``[groups, size]``."""

    eps: float
    """The number added to the mean of squares."""

    def __init__(self, groups: int, size: int, eps: float) -> None:
        self.weight = Tensor.declare([groups, size])
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x``, of shape ``[batch, groups, size]``, normalized over its last dimension."""
        wide = F.cast(x, DType.float32)
        mean = F.sum(wide * wide) * (1.0 / int(x.shape[-1]))
        per_group = F.broadcast_to(F.rsqrt(mean + self.eps), x.shape, dims=[0, 1])
        return F.cast(wide * per_group, x.dtype) * self.weight


class GatedDeltaProduct(GatedDeltaNet):
    """A recurrence in which each token stores several values, and heads are normalized in groups.

    A group is the heads that share a query. They are normalized after they passed the gate.
    """

    def make_norm(self) -> Module[[Tensor], Tensor]:
        """Returns the normalization of the groups."""
        config = self.config
        groups = config.linear_num_key_heads
        values = config.linear_num_value_heads * config.linear_value_head_dim
        return GroupNorm(groups, values // groups, config.rms_norm_eps)

    def gate_heads(self, read: Tensor, gate: Tensor) -> Tensor:
        """Lets through what ``gate`` says of what the heads have read, and normalizes that."""
        batch, values = read.shape
        groups = self.config.linear_num_key_heads
        shape: list[DimLike] = [batch, groups, int(values) // groups]
        passed = F.reshape(read, shape) * F.silu(F.reshape(gate, shape))
        return F.reshape(self.norm(passed), [batch, values])


class SquaredReLUMLP(Module[[Tensor], Tensor]):
    """A feed-forward layer without a gate: ``down_proj(relu(up_proj(x)) ** 2)``."""

    up_proj: Linear
    """The projection to ``intermediate_size``."""

    down_proj: Linear
    """The projection back to ``hidden_size``."""

    def __init__(self, config: Dory2Config) -> None:
        self.up_proj = Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        """Returns the result of the layer, of the same type as ``x``."""
        hidden = F.relu(self.up_proj(x))
        return self.down_proj(hidden * hidden)


class LoopConditions(Module[[], None]):
    """What a layer does differently in one loop.

    The checkpoint has projections from a vector that depends only on the loop. So their results are
    constants, which :mod:`.weight_adapters` computes.
    """

    scale: Tensor
    """What the normalized input is multiplied by."""

    shift: Tensor
    """What is added to it then."""

    adapter_gate: Tensor
    """What the inner elements of the adapter are multiplied by."""

    gate: Tensor
    """What the result of the layer is multiplied by."""

    def __init__(self, config: Dory2Config) -> None:
        self.scale = Tensor.declare([config.hidden_size])
        self.shift = Tensor.declare([config.hidden_size])
        self.adapter_gate = Tensor.declare([config.loop_adapter_rank])
        self.gate = Tensor.declare([config.hidden_size])


class Dory2Layer(Module[..., Tensor]):
    """A recurrence, attention or a feed-forward layer, on normalized input and added to it.

    Args:
        config: The hyperparameters of the model.
        kind: What the layer is. See ``config.layer_types``.
        num_conditions: The number of loops that it behaves differently in, or 0 if it does not know
            its loop.
    """

    norm: RMSNorm
    """The normalization of the input."""

    mixer: TokenMixer | SquaredReLUMLP
    """The recurrence, attention or feed-forward layer."""

    down_proj: Linear | None
    """The first part of the adapter, which adds a low-rank projection of the input to it."""

    up_proj: Linear | None
    """The second part of the adapter."""

    conditions: ModuleList[LoopConditions]
    """What is different in each loop. Empty if the layer does not know its loop."""

    def __init__(self, config: Dory2Config, kind: str, *, num_conditions: int) -> None:
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if kind == "linear_attention":
            self.mixer = GatedDeltaProduct(config)
        elif kind == "full_attention":
            self.mixer = DecoderAttention(config, sliding_window=None)
        else:
            self.mixer = SquaredReLUMLP(config)
        self.down_proj = self.up_proj = None
        if num_conditions:
            self.down_proj = Linear(config.hidden_size, config.loop_adapter_rank)
            self.up_proj = Linear(config.loop_adapter_rank, config.hidden_size)
        self.conditions = ModuleList(
            LoopConditions(config) for _ in range(num_conditions)
        )

    def state_types(
        self, sequences: list[DimLike], max_seq_len: DimLike
    ) -> tuple[TensorType, ...]:
        """The types of the states for one loop, of which a feed-forward layer has none."""
        if isinstance(self.mixer, TokenMixer):
            return self.mixer.state_types(sequences, max_seq_len)
        return ()

    def forward(self, x: Tensor, pos: Tensor, *states: Tensor, loop: int = 0) -> Tensor:
        """Returns the next representation of each token, of the same type as ``x``.

        Args:
            x: The representation of each new token, of shape ``[batch, hidden_size]``.
            pos: The position of each new token.
            *states: What the layer remembers from earlier tokens in the same loop.
            loop: Which of the ``conditions`` to use, if there are any.
        """
        y = self.norm(x)
        if self.down_proj is not None and self.up_proj is not None:
            conditions = self.conditions[loop]
            y = y * conditions.scale + conditions.shift
            y = y + self.up_proj(self.down_proj(y) * conditions.adapter_gate)
        if isinstance(self.mixer, TokenMixer):
            history, state = states
            y = self.mixer(y, history, state, None, None, pos)
        else:
            y = self.mixer(y)
        return x + (y * self.conditions[loop].gate if self.conditions else y)


class LoopEntry(Module[[Tensor, Tensor], Tensor]):
    """What the recurrent layers get in a loop after the first."""

    scale: Tensor
    """What the normalized state is multiplied by."""

    shift: Tensor
    """What is added to it then."""

    input_mix: Tensor
    """How much of the result of the input layers is added."""

    def __init__(self, config: Dory2Config) -> None:
        self.scale = Tensor.declare([config.hidden_size])
        self.shift = Tensor.declare([config.hidden_size])
        self.input_mix = Tensor.declare([config.hidden_size])

    def forward(self, normalized: Tensor, first: Tensor) -> Tensor:
        """Returns the input of the loop from its normalized state and what the first one got."""
        return normalized * self.scale + self.shift + first * self.input_mix


class LoopExit(Module[[Tensor, Tensor, Tensor], Tensor]):
    """How far the state moves in one loop towards what the last recurrent layer returns."""

    rate: Tensor
    """How far each element moves at most: 1 is all the way. It is the product of two factors of the
    checkpoint."""

    def __init__(self, config: Dory2Config) -> None:
        self.rate = Tensor.declare([config.hidden_size])

    def forward(self, state: Tensor, target: Tensor, openness: Tensor) -> Tensor:
        """Returns the next state, for ``openness`` between 0 and 1."""
        return state + openness * self.rate * (target + state * -1.0)


class Dory2ForCausalLM(CausalLM):
    """A Dory 2.0 model that reads one token per sequence and predicts the next.

    It has fewer layers than its depth, because those in the middle run several times. Each of these
    loops has caches and recurrent states of its own, and moves a state towards what its last layer
    returns.

    .. code-block:: python

        from obelisk.pipelines.architectures.dory2 import Dory2Config, Dory2ForCausalLM

        model = Dory2ForCausalLM(Dory2Config.dory2_4b(num_loops=2))
        graph = model.trace_decode(batch_size=4, max_seq_len=4096)
        assert graph.outputs[0].shape == [4]

    Args:
        config: The hyperparameters of the model.
        return_logits: Whether to return the logits of the next token instead of the most
            likely one.
    """

    config: Dory2Config
    """The hyperparameters of the model."""

    return_logits: bool
    """Whether the result is the logits rather than the most likely token."""

    embed_tokens: Embedding
    """The vector of each token of the vocabulary."""

    layers: ModuleList[Dory2Layer]
    """The layers, each once."""

    entry_norm: RMSNorm | None
    """The normalization of the state before a loop after the first, if there is one."""

    entries: ModuleList[LoopEntry]
    """The start of each loop but the first."""

    update_proj: Linear
    """The projection that says how far each element of the state moves in a loop."""

    exits: ModuleList[LoopExit]
    """The end of each loop."""

    norm: RMSNorm
    """The normalization before the LM head."""

    lm_head: Linear
    """The projection to logits."""

    def __init__(self, config: Dory2Config, *, return_logits: bool = False) -> None:
        self.config = config
        self.return_logits = return_logits
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        num_conditions = dict.fromkeys(config.recurrent_layers, config.num_loops)
        num_conditions |= dict.fromkeys(config.output_layers, 1)
        self.layers = ModuleList(
            Dory2Layer(config, kind, num_conditions=num_conditions.get(i, 0))
            for i, kind in enumerate(config.layer_types)
        )
        self.entry_norm = None
        if config.num_loops > 1:
            self.entry_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.entries = ModuleList(
            LoopEntry(config) for _ in range(config.num_loops - 1)
        )
        self.update_proj = Linear(config.hidden_size, config.hidden_size, bias=True)
        self.exits = ModuleList(LoopExit(config) for _ in range(config.num_loops))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = Linear(config.hidden_size, config.vocab_size)

    def forward(
        self,
        token_ids: Tensor,
        pos: Tensor,
        *states: Tensor,
        last: Tensor | None = None,
    ) -> Tensor:
        """Runs one decode step, or reads a chunk of a prompt.

        Args:
            token_ids: The current token of each sequence, of shape ``[batch]``.
            pos: The position of each of those tokens, of shape ``[batch]``.
            *states: The two states of each layer that has some, in the order in which layers run.
                They are updated in place.
            last: For a chunk, which has several tokens of each sequence: the row of the last token
                of each, of shape ``[batch]``. Only these get a prediction.

        Returns:
            The most likely next token of each sequence, of shape ``[batch]``, or the
            logits of all, of shape ``[batch, vocab_size]``.
        """
        config = self.config
        unused = iter(states)

        def run(layers: range, x: Tensor, *, loop: int = 0) -> Tensor:
            for i in layers:
                layer = self.layers[i]
                has_states = isinstance(layer.mixer, TokenMixer)
                own = [next(unused), next(unused)] if has_states else []
                x = layer(x, pos, *own, loop=loop)
            return x

        first = run(range(config.n_input_layers), self.embed_tokens(token_ids))
        state = first
        for loop, leave in enumerate(self.exits):
            x = begin = state + first
            if loop > 0 and self.entry_norm is not None:
                x = self.entries[loop - 1](self.entry_norm(begin), first)
            x = run(config.recurrent_layers, x, loop=loop)
            state = leave(state, x, F.sigmoid(self.update_proj(begin)))
        x = run(config.output_layers, state)
        if last is not None:
            x = F.gather(x, last)
        logits = self.lm_head(self.norm(x))
        return logits if self.return_logits else F.argmax(logits)

    def _input_types(
        self, rows: DimLike, sequences: list[DimLike], max_seq_len: DimLike
    ) -> list[TensorType]:
        config = self.config
        order = [
            *range(config.n_input_layers),
            *[*config.recurrent_layers] * config.num_loops,
            *config.output_layers,
        ]
        per_token = TensorType(DType.int32, [rows], self.device)
        states = [
            state
            for i in order
            for state in self.layers[i].state_types(sequences, max_seq_len)
        ]
        return [per_token, per_token, *states]
