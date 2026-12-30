"""The base class of modules."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Iterator, Mapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any

from .._context import contextvar_context
from ..dtype import DType
from ..graph import DeviceRef, Graph, TensorType
from ..tensor import Tensor, bind_parameters, defaults

_CHILD_NAMES: ContextVar[Mapping[int, str]] = ContextVar(
    "_CHILD_NAMES", default=MappingProxyType({})
)
"""The attribute name of each module below the one being traced, by ``id``."""


class Module[**P, R]:
    """A function with parameters, and the unit that models are composed of.

    A subclass creates its parameters and its child modules in ``__init__`` and
    computes its result in :meth:`forward`. Any attribute that is a
    :class:`~obelisk.tensor.Tensor` is a parameter, and any that is a ``Module`` is a
    child. Hold a list of children in a :class:`~obelisk.nn.ModuleList`.

    ``Module`` is generic over the signature of ``forward``: first the list of its
    parameter types, then its return type. A type checker then knows what calling the
    module takes and returns:

    .. code-block:: python

        from obelisk.graph import TensorType
        from obelisk.nn import Linear, Module
        from obelisk.tensor import Tensor

        class Residual(Module[[Tensor], Tensor]):
            proj: Linear

            def __init__(self, dim: int) -> None:
                self.proj = Linear(dim, dim)

            def forward(self, x: Tensor) -> Tensor:
                return x + self.proj(x)

        model = Residual(1024)
        assert dict(model.parameters) == {"proj.weight": model.proj.weight}

        graph = model.trace(TensorType(model.dtype, ["batch", 1024], model.device))
        assert list(graph.parameters) == ["proj_weight"]

    The *qualified name* of a parameter or a descendant is the path of attribute names
    that leads to it, joined by periods, such as ``proj.weight``.
    """

    def forward(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Computes the result of the module. Subclasses must override it.

        Call the module rather than this method, so that the operations it adds are
        named after it.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Calls :meth:`forward`."""
        name = _CHILD_NAMES.get().get(id(self))
        if name is None:
            return self.forward(*args, **kwargs)
        with Graph.current.name_scope(name):
            return self.forward(*args, **kwargs)

    def _attributes(self) -> Iterable[tuple[str, Any]]:
        """Iterates over everything the module holds, by name."""
        return vars(self).items()

    @property
    def local_parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Iterates over the name and tensor of each parameter held directly."""
        for name, value in self._attributes():
            if isinstance(value, Tensor):
                yield name, value

    @property
    def parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Iterates over the qualified name and tensor of every parameter.

        A module's own parameters come before those of its children. A tensor that is
        held in several places comes once, under the first name.
        """
        seen: set[Tensor] = set()
        holders: list[tuple[str, Module[..., Any]]] = [("", self), *self.descendants]
        for path, module in holders:
            for name, tensor in module.local_parameters:
                if tensor not in seen:
                    seen.add(tensor)
                    yield f"{path}.{name}" if path else name, tensor

    @property
    def children(self) -> Iterator[tuple[str, Module[..., Any]]]:
        """Iterates over the name and module of each child."""
        for name, value in self._attributes():
            if isinstance(value, Module):
                yield name, value

    @property
    def descendants(self) -> Iterator[tuple[str, Module[..., Any]]]:
        """Iterates over the qualified name and module of every descendant."""
        for name, child in self.children:
            yield name, child
            for path, descendant in child.descendants:
                yield f"{name}.{path}", descendant

    @property
    def device(self) -> DeviceRef:
        """The device of the parameters, or the default one if there are none.

        Use it for the types passed to :meth:`trace`.

        Raises:
            ValueError: If the parameters are on several devices.
        """
        devices = {tensor.device for _, tensor in self.parameters}
        if len(devices) > 1:
            raise ValueError(f"parameters are on several devices: {devices}")
        return devices.pop() if devices else defaults()[1]

    @property
    def dtype(self) -> DType:
        """The dtype of the parameters, or the default one if there are none.

        Parameters of a packed dtype, such as ``mxfp4``, do not count: they are multiplied by
        tensors of another one.

        Raises:
            ValueError: If the parameters have several dtypes.
        """
        dtypes = {tensor.dtype for _, tensor in self.parameters}
        dtypes = {dtype for dtype in dtypes if not dtype.is_packed}
        if len(dtypes) > 1:
            raise ValueError(f"parameters have several dtypes: {dtypes}")
        return dtypes.pop() if dtypes else defaults()[0]

    def trace(
        self,
        *input_types: TensorType,
        name: str | None = None,
        **keyword_types: TensorType,
    ) -> Graph:
        """Runs :meth:`forward` on symbolic inputs and records what it computes.

        .. code-block:: python

            from obelisk.graph import TensorType
            from obelisk.nn import Linear

            model = Linear(1024, 4096)
            x_type = TensorType(model.dtype, ["batch", 1024], device=model.device)
            graph = model.trace(x_type, name="project")
            assert graph.outputs[0].shape == ["batch", 4096]

        Args:
            *input_types: The type of each positional argument of ``forward``.
            name: The name of the graph, which the generated functions are named after.
                Defaults to the name of the class in lower case.
            **keyword_types: The type of each keyword argument of ``forward``.

        Returns:
            A verified graph. Its inputs are named after the arguments of ``forward``,
            and its parameters after their qualified names, with ``_`` for periods.

        Raises:
            TypeError: If ``forward`` does not take that many arguments.
            GraphBuildError: If ``forward`` calls an operation on types that it does
                not support.
        """
        inputs = _name_inputs(self, input_types)
        inputs |= keyword_types
        parameters: dict[str, Tensor] = {}
        for path, tensor in self.parameters:
            parameters[_unique_identifier(path, {*inputs, *parameters})] = tensor

        graph = Graph(
            type(self).__name__.lower() if name is None else name,
            inputs,
            parameters={name: tensor.type for name, tensor in parameters.items()},
        )
        values = {tensor: graph.parameters[name] for name, tensor in parameters.items()}
        child_names = {
            id(child): path.rpartition(".")[2] for path, child in self.descendants
        }
        with (
            graph,
            bind_parameters(values),
            contextvar_context(_CHILD_NAMES, child_names),
        ):
            # The signature of `forward` is only known to the type checker.
            module: Any = self
            args = [Tensor.from_graph_value(value) for value in graph.inputs]
            num_positional = len(args) - len(keyword_types)
            keywords = dict(zip(keyword_types, args[num_positional:], strict=True))
            result = module(*args[:num_positional], **keywords)
            graph.output(*(result if isinstance(result, (tuple, list)) else [result]))
        return graph

    def __rich_repr__(self) -> Iterable[Any]:
        """Yields the fields that ``repr`` shows: the children, by default."""
        yield from self.children

    def __repr__(self) -> str:
        # Imported here because it is the only use of `rich`, which a machine that only runs
        # megakernels need not have.
        from rich.pretty import pretty_repr

        return pretty_repr(self)


def _name_inputs(
    module: Module[..., Any], input_types: tuple[TensorType, ...]
) -> dict[str, TensorType]:
    """Names each input type after the argument of ``forward`` that it is for."""
    signature = inspect.signature(module.forward)
    named: dict[str, TensorType] = {}
    for name, value in signature.bind(*input_types).arguments.items():
        if signature.parameters[name].kind is inspect.Parameter.VAR_POSITIONAL:
            named |= {f"{name}_{i}": input_type for i, input_type in enumerate(value)}
        else:
            named[name] = value
    return named


def _unique_identifier(path: str, taken: set[str]) -> str:
    """Turns a qualified name into an identifier that is not in ``taken``."""
    base = re.sub(r"\W", "_", path, flags=re.ASCII)
    if base[0].isdigit():
        base = f"p_{base}"
    name, suffix = base, 2
    while name in taken:
        name, suffix = f"{base}_{suffix}", suffix + 1
    return name
