"""The graph builder."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..artifact import BufferRole, EmittedMojo
from ..compiler import LoweredGraph, Rewrites, Stage, Target
from ..errors import GraphBuildError
from ..metal.artifact import EmittedMetal
from .type import TensorType
from .value import StrongTensorValueLike, TensorValue

_CURRENT_GRAPH: ContextVar[Graph] = ContextVar("_CURRENT_GRAPH")


class _CurrentGraph:
    """Lets ``Graph.current`` be read on the class, like a property on an instance."""

    def __get__(self, instance: object, owner: type[Graph]) -> Graph:
        try:
            return _CURRENT_GRAPH.get()
        except LookupError:
            raise GraphBuildError(
                "no graph is active: call operations inside `with Graph(...)`, or in "
                "the `forward` of a module that is being traced"
            ) from None


class Graph:
    """A function over whole tensors, and the input to the compiler.

    Operations add themselves to the graph whose ``with`` block they run in. Leaving
    the block verifies the graph.

    .. code-block:: python

        from obelisk.dtype import DType
        from obelisk.graph import DeviceRef, Graph, TensorType, ops

        x_type = TensorType(DType.float16, ["batch", 4096], DeviceRef.GPU())
        w_type = TensorType(DType.float16, [4096, 4096], DeviceRef.GPU())
        weights = {"w1": w_type, "w2": w_type}
        with Graph("mlp", {"x": x_type}, parameters=weights) as graph:
            (x,) = graph.inputs
            w1, w2 = graph.parameters.values()
            graph.output(ops.relu(x @ w1) @ w2)

        mojo = graph.emit_mojo().source

    To build a graph from a module, use :meth:`obelisk.nn.Module.trace`.

    Args:
        name: The name of the graph. The emitted functions are named after it.
        input_types: The type of each input. A mapping also names them.
        parameters: The type of each parameter by name. A parameter is an input that is
            fixed before the graph first runs, such as a weight, so the compiler may
            derive new weights from it. See
            :attr:`~obelisk.compiler.LoweredGraph.init`.
    """

    current = _CurrentGraph()
    """The active graph. Reading it raises :class:`~obelisk.errors.GraphBuildError` if
    there is none."""

    name: str
    """The name of the graph."""

    inputs: tuple[TensorValue, ...]
    """The inputs, without the parameters."""

    parameters: Mapping[str, TensorValue]
    """The parameters by name."""

    outputs: tuple[TensorValue, ...] | None
    """The outputs, or ``None`` until :meth:`output` is called."""

    def __init__(
        self,
        name: str,
        input_types: Iterable[TensorType] | Mapping[str, TensorType] = (),
        *,
        parameters: Mapping[str, TensorType] = MappingProxyType({}),
    ) -> None:
        # Loads the compiler, which not every machine that imports this module has.
        from .._native import NativeContext

        self.name = name
        self.outputs = None
        self._native = NativeContext()
        self._tokens: list[Token[Graph]] = []
        self._name_scope: list[str] = []
        self._op_counts: dict[str, int] = {}

        input_names: list[str | None]
        if isinstance(input_types, Mapping):
            input_names = [str(name) for name in input_types]
            types = list(input_types.values())
            if clash := input_types.keys() & parameters.keys():
                raise GraphBuildError(
                    f"names of both an input and a parameter: {clash}"
                )
        else:
            types = list(input_types)
            input_names = [None] * len(types)

        self._argument_names = [*input_names, *parameters]
        self._handle = self._native.create_graph(
            name,
            [t._to_native(self._native) for t in [*types, *parameters.values()]],
            self._argument_names,
        )
        arguments = [
            TensorValue._from_handle(
                self, self._native.get_graph_input(self._handle, i)
            )
            for i in range(len(self._argument_names))
        ]
        self.inputs = tuple(arguments[: len(types)])
        self.parameters = MappingProxyType(
            dict(zip(parameters, arguments[len(types) :], strict=True))
        )

    def __enter__(self) -> Graph:
        self._tokens.append(_CURRENT_GRAPH.set(self))
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        _CURRENT_GRAPH.reset(self._tokens.pop())
        if exc_type is None:
            self.verify()

    @contextmanager
    def name_scope(self, name: str) -> Generator[None]:
        """Prefixes the names of operations added in the block with ``name``.

        The names show up in the IR that the compiler prints. They have no effect on
        what it generates.
        """
        self._name_scope.append(name)
        try:
            yield
        finally:
            self._name_scope.pop()

    def output(self, *outputs: StrongTensorValueLike) -> None:
        """Sets the outputs, which completes the graph.

        Args:
            *outputs: The values that the graph returns.

        Raises:
            GraphBuildError: If the graph already has outputs, or if an output belongs
                to another graph.
        """
        self._check_open()
        values = tuple(TensorValue(output) for output in outputs)
        self._native.set_output(self._handle, [v._handle_in(self) for v in values])
        self.outputs = values

    def verify(self) -> None:
        """Checks that the graph is well formed.

        Raises:
            VerificationError: If it is not, for example because it has no outputs.
        """
        self._native.verify_graph(self._handle)

    def to_ir(self) -> str:
        """Returns the graph as text, which :func:`obelisk.compiler.parse_ir` reads."""
        return self._native.print_ir(self._handle)

    def compile(
        self,
        stage: Stage | str | None = None,
        *,
        target: Target = Target.HOPPER,
        rewrites: Rewrites = Rewrites(),
    ) -> LoweredGraph:
        """Lowers a copy of the graph to ``stage``, verifying it after every pass.

        Args:
            stage: The stage to stop at. Defaults to the last one of ``target``.
            target: The GPU to compile for.
            rewrites: The algebraic rewrites to apply on the way.

        Returns:
            The lowered graph. This graph is unchanged and can be compiled again.

        Raises:
            CompileError: If a pass does not support the graph.
        """
        stage = target.last_stage if stage is None else Stage.parse(stage)
        is_parameter = self._parameter_flags()
        handle, init_handle, sources = self._native.compile_graph(
            self._handle, int(stage), is_parameter, rewrites._as_tuple(), target
        )
        init = None
        if init_handle is not None:
            init = LoweredGraph(
                self._native,
                init_handle,
                target=target,
                name=f"{self.name}_init",
                inputs=[
                    (name, BufferRole.WEIGHT)
                    for name in self._native.graph_input_names(init_handle)
                ],
            )
        arguments = [
            (name or f"input_{i}", BufferRole.WEIGHT if fixed else BufferRole.INPUT)
            for i, (name, fixed) in enumerate(
                zip(self._argument_names, is_parameter, strict=True)
            )
        ]
        return LoweredGraph(
            self._native,
            handle,
            target=target,
            stage=stage,
            name=self.name,
            init=init,
            inputs=[
                (f"{self.name}_init.out_{i}", BufferRole.DERIVED)
                if from_init
                else arguments[i]
                for from_init, i in sources
            ],
        )

    def emit_mojo(
        self,
        *,
        target: Target = Target.HOPPER,
        num_sms: int | None = None,
        group_m: int = 8,
        emit_baseline: bool = True,
        emit_checks: bool = False,
        profile: bool = False,
        rewrites: Rewrites = Rewrites(),
    ) -> EmittedMojo:
        """Compiles the graph and generates Mojo source for ``target``.

        .. code-block:: python

            from obelisk.graph import TensorType
            from obelisk.nn import SwiGLUBlock

            block = SwiGLUBlock(2048, 6144)
            graph = block.trace(TensorType(block.dtype, ["B", 2048], block.device))
            emitted = graph.emit_mojo(emit_baseline=False)
            assert emitted.buffers[0].name == "x"

        Args:
            target: The GPU to compile for.
            num_sms: The number of SMs to run on. It must not exceed what the GPU has.
                Defaults to the 132 of an H100 or the 148 of a B200.
            group_m: The height, in tiles, of the groups in which tiles are handed to
                SMs.
            emit_baseline: Whether to also generate the same math as separate kernels,
                for comparison.
            emit_checks: Whether to also generate a CPU reference and a check of the
                kernels' PTX, for tests.
            profile: Whether the megakernel records when each of its tasks runs, for
                :meth:`obelisk.engine.Model.timeline`. Recording costs time, so measure
                speed without it. It leaves out the separate kernels.
            rewrites: The algebraic rewrites to apply.

        Returns:
            The generated source and its static resource use.

        Raises:
            CompileError: If the graph cannot be compiled for ``target``.
        """
        return self.compile(target=target, rewrites=rewrites).emit_mojo(
            num_sms=num_sms,
            group_m=group_m,
            emit_baseline=emit_baseline,
            emit_checks=emit_checks,
            profile=profile,
        )

    def emit_metal(self, *, rewrites: Rewrites = Rewrites()) -> EmittedMetal:
        """Compiles the graph and generates Metal source for Apple GPUs.

        .. code-block:: python

            from obelisk.graph import TensorType
            from obelisk.nn import SwiGLUBlock

            block = SwiGLUBlock(2048, 6144)
            graph = block.trace(TensorType(block.dtype, ["B", 2048], block.device))
            assert graph.emit_metal().buffers[0].name == "x"

        Args:
            rewrites: The algebraic rewrites to apply.

        Returns:
            The generated source, and the dispatches that run it.

        Raises:
            CompileError: If the graph cannot be compiled for this target.
        """
        return self.compile(target=Target.APPLE, rewrites=rewrites).emit_metal()

    def dump_stages(
        self,
        out_dir: str | Path,
        *,
        target: Target = Target.HOPPER,
        rewrites: Rewrites = Rewrites(),
    ) -> Path:
        """Runs every stage and writes each result as text (``.plir``) and as a
        diagram (``.dot``).

        Args:
            out_dir: The directory to write to. It is created if it does not exist.
            target: The GPU to compile for.
            rewrites: The algebraic rewrites to apply.

        Returns:
            ``out_dir`` as a path.
        """
        self._native.trace_dir(
            self._handle,
            str(out_dir),
            self._parameter_flags(),
            rewrites._as_tuple(),
            target,
        )
        return Path(out_dir)

    def _parameter_flags(self) -> list[bool]:
        """Returns, for each argument of the graph, whether it is a parameter."""
        return [False] * len(self.inputs) + [True] * len(self.parameters)

    def _check_open(self) -> None:
        if self.outputs is not None:
            raise GraphBuildError(
                f"graph `{self.name}` is complete: its outputs are set"
            )

    def _add_op(self, name: str, build: Callable[..., int], *args: Any) -> TensorValue:
        """Appends one operation and returns its result.

        Args:
            name: What to call the operation in printed IR.
            build: The function of the compiler that creates it.
            *args: The arguments of ``build`` between the graph and the name. Tensors
                are replaced by their handles.
        """
        return TensorValue._from_handle(self, self._build_op(name, build, *args))

    def _add_op_with_two_results(
        self, name: str, build: Callable[..., tuple[int, int]], *args: Any
    ) -> tuple[TensorValue, TensorValue]:
        """Appends one operation that has two results. See :meth:`_add_op`."""
        first, second = self._build_op(name, build, *args)
        return (
            TensorValue._from_handle(self, first),
            TensorValue._from_handle(self, second),
        )

    def _build_op[T](self, name: str, build: Callable[..., T], *args: Any) -> T:
        """Appends one operation and returns the handles of its results."""
        self._check_open()
        lowered = [
            a._handle_in(self) if isinstance(a, TensorValue) else a for a in args
        ]
        return build(self._handle, *lowered, self._unique_name(name))

    def _unique_name(self, op: str) -> str:
        """Returns a name for an operation in the current scope, numbering repeats."""
        name = ".".join([*self._name_scope, op])
        count = self._op_counts[name] = self._op_counts.get(name, 0) + 1
        return name if count == 1 else f"{name}{count}"

    def __str__(self) -> str:
        return self.to_ir()

    def __repr__(self) -> str:
        return (
            f"Graph({self.name!r}, inputs={len(self.inputs)}, "
            f"parameters={len(self.parameters)})"
        )
