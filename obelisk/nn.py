"""Thin PyTorch-like `Module` / `Parameter` layer lowering into `obelisk.Graph`.

Because `mkg.graph` has no mutable weight state or constant-weight op yet,
`Parameter`s declared on a `Module` are collected deterministically and bound
as explicit ungated `mkg.graph` inputs when traced via `trace(...)`,
`Module.to_graph(...)`, or `Graph(name, forward=module, input_types=...)`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from . import ops
from .errors import GraphBuildError
from .graph import CURRENT_GRAPH, Graph, TensorValue
from .types import DType, Device, ShapeLike, TensorType

_IDENT_SANITIZE = re.compile(r"[^0-9A-Za-z_]")


def _sanitize_param_name(path: str) -> str:
    cleaned = _IDENT_SANITIZE.sub("_", path)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned


class Parameter:
    """Declarative specification of a model weight tensor bound as a graph input.

    Outside a trace, accessing `self.weight` on a `Module` returns this
    `Parameter` specification. Inside an active `Graph` trace that bound this
    parameter, accessing `self.weight` returns its `TensorValue` handle.
    """

    def __init__(
        self,
        shape: ShapeLike,
        *,
        dtype: DType | str = DType.F16,
        device: Device | str = Device.gpu(0),
        name: str | None = None,
    ) -> None:
        self.type = TensorType(dtype, shape, device)
        self.name = name

    @property
    def shape(self):
        return self.type.shape

    @property
    def dtype(self) -> DType:
        return self.type.dtype

    @property
    def device(self) -> Device:
        return self.type.device

    def __repr__(self) -> str:
        name_part = f", name={self.name!r}" if self.name else ""
        return f"Parameter({self.type}{name_part})"


class Module:
    """PyTorch-style composable module that traces cleanly into an `mkg.graph`."""

    _modules: dict[str, Module]
    _parameters: dict[str, Parameter]

    def __init__(self) -> None:
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_parameters", {})

    def __setattr__(self, name: str, value: Any) -> None:
        modules = self.__dict__.get("_modules")
        params = self.__dict__.get("_parameters")
        if modules is not None and params is not None:
            if isinstance(value, Module):
                params.pop(name, None)
                modules[name] = value
            elif isinstance(value, Parameter):
                modules.pop(name, None)
                params[name] = value
            else:
                modules.pop(name, None)
                params.pop(name, None)
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> Any:
        val = object.__getattribute__(self, name)
        if isinstance(val, Parameter):
            graph = CURRENT_GRAPH.get()
            if graph is not None:
                bound = graph._param_bindings.get(id(val))
                if bound is None:
                    raise GraphBuildError(
                        f"Parameter `{name}` ({val.type}) is not bound in active graph `{graph.name}`. "
                        "Trace the module with `obelisk.trace(model, ...)` or "
                        "`Graph(name, forward=model, input_types=...)`."
                    )
                return bound
        return val

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        """Yields `(dotted_name, Parameter)` across the module tree, deduplicating tied weights."""
        seen: set[int] = set()
        yield from self._iter_named_parameters(prefix, seen)

    def _iter_named_parameters(
        self, prefix: str, seen: set[int]
    ) -> Iterator[tuple[str, Parameter]]:
        for name, param in self._parameters.items():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                full = f"{prefix}.{name}" if prefix else name
                yield full, param
        for name, mod in self._modules.items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from mod._iter_named_parameters(sub_prefix, seen)

    def parameters(self) -> Iterator[Parameter]:
        for _, param in self.named_parameters():
            yield param

    def named_modules(self, prefix: str = "") -> Iterator[tuple[str, Module]]:
        yield prefix, self
        for name, mod in self._modules.items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(sub_prefix)

    def _collect_bound_parameters(
        self, reserved_names: set[str] | None = None
    ) -> list[tuple[int, str, TensorType]]:
        entries: list[tuple[int, str, TensorType]] = []
        used_names: set[str] = set(reserved_names) if reserved_names else set()
        for dotted, param in self.named_parameters():
            raw = param.name if param.name is not None else dotted
            ident = _sanitize_param_name(raw)
            unique = ident
            suffix = 2
            while unique in used_names:
                unique = f"{ident}_{suffix}"
                suffix += 1
            used_names.add(unique)
            entries.append((id(param), unique, param.type))
        return entries

    @contextmanager
    def _trace_scope(self) -> Generator[None, None, None]:
        tagged = _attach_scope_hints(self)
        try:
            yield
        finally:
            for child in tagged:
                if "_scope_hint" in child.__dict__:
                    delattr(child, "_scope_hint")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        graph = CURRENT_GRAPH.get()
        if graph is None:
            return self.forward(*args, **kwargs)
        scope = getattr(self, "_scope_hint", "")
        with graph.name_scope(scope):
            return self.forward(*args, **kwargs)

    def to_graph(
        self,
        name: str,
        input_types: Sequence[TensorType] | Mapping[str, TensorType],
        *,
        input_names: Sequence[str | None] | None = None,
    ) -> Graph:
        """Traces this module into a verified `mkg.graph`."""
        return trace(self, input_types, name=name, input_names=input_names)


def _attach_scope_hints(root: Module) -> list[Module]:
    """Temporarily tags child modules with their attribute names for provenance."""
    tagged: list[Module] = []

    def walk(mod: Module) -> None:
        for attr, child in mod._modules.items():
            object.__setattr__(child, "_scope_hint", attr)
            tagged.append(child)
            walk(child)

    walk(root)
    return tagged


class Linear(Module):
    """Bias-free linear projection `x @ weight` with weight shape `[in_features, out_features]`.

    Note: matches `mkg.matmul`'s current `[M, K] @ [K, N]` convention without
    introducing an implicit transpose or bias add (neither op exists in `mkg` yet).
    """

    def __init__(
        self,
        in_features: int | str,
        out_features: int | str,
        *,
        dtype: DType | str = DType.F16,
        device: Device | str = Device.gpu(0),
        out_dtype: DType | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = DType.parse(out_dtype) if out_dtype is not None else None
        self.weight = Parameter((in_features, out_features), dtype=dtype, device=device)

    def forward(self, x: TensorValue) -> TensorValue:
        return ops.matmul(x, self.weight, dtype=self.out_dtype)


class ReLU(Module):
    """Elementwise ReLU module (`mkg.relu`)."""

    def forward(self, x: TensorValue) -> TensorValue:
        return ops.relu(x)


class Sequential(Module):
    """Applies a sequence of modules in order."""

    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self._ordered: list[Module] = []
        for idx, mod in enumerate(modules):
            if not isinstance(mod, Module):
                raise TypeError(f"Sequential expects Module elements, got {type(mod).__name__}")
            setattr(self, f"layer{idx}", mod)
            self._ordered.append(mod)

    def forward(self, x: TensorValue) -> TensorValue:
        for mod in self._ordered:
            x = mod(x)
        return x


def trace(
    fn_or_module: Callable[..., Any],
    input_types: Sequence[TensorType] | Mapping[str, TensorType],
    *,
    name: str | None = None,
    input_names: Sequence[str | None] | None = None,
) -> Graph:
    """Traces a Python function or `nn.Module` into a verified `mkg.graph`."""
    graph_name = name
    if graph_name is None:
        if isinstance(fn_or_module, Module):
            graph_name = _sanitize_param_name(type(fn_or_module).__name__.lower())
        else:
            raw = getattr(fn_or_module, "__name__", "graph")
            graph_name = _sanitize_param_name(raw)

    return Graph(
        graph_name,
        forward=fn_or_module,
        input_types=input_types,
        input_names=input_names,
    )
