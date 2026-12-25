"""The Python module of a graph.

Emitted code describes its graph with a `Megakernel`. Everything else that running it from
Python takes is the same for every graph, and lives here. `obelisk/engine.py` is the caller.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from max.gpu.host import DeviceContext

from .buffers import Buffers


trait Megakernel:
    """What the emitted source of a graph provides."""

    comptime Prepared: Movable & Deinitable
    """What `prepare` builds and every launch reuses."""

    @staticmethod
    def init(params: Buffers, bufs: Buffers, dims: List[Int]) raises:
        """Fills the derived weights among `bufs` from the model's own weights."""
        ...

    @staticmethod
    def prepare(ctx: DeviceContext, bufs: Buffers, dims: List[Int]) raises -> Self.Prepared:
        """Checks `bufs` and builds what every launch on them shares. The result may hold
        their addresses, which do not keep them alive."""
        ...

    @staticmethod
    def launch(
        ctx: DeviceContext, mut prepared: Self.Prepared, dims: List[Int], separate: Bool
    ) raises:
        """Starts one run: as one megakernel, or as `separate` kernels."""
        ...


struct Model[Graph: Megakernel](Movable, Writable):
    """A graph with the device buffers it runs on. Host memory is passed as an address."""

    var ctx: DeviceContext[]
    var bufs: Buffers
    """The inputs and outputs of the graph, in its order."""
    var params: Buffers
    """The inputs of `init`, held only until it has run."""
    var dims: List[Int]
    """The sizes of the symbolic dimensions."""
    var prepared: Optional[Self.Graph.Prepared]

    def __init__(out self, sizes: PythonObject, dims: PythonObject) raises:
        """Allocates a zeroed buffer for each size in bytes."""
        self.ctx = DeviceContext()
        self.bufs = Buffers()
        self.params = Buffers()
        self.dims = List[Int]()
        self.prepared = None
        for size in sizes:
            var buf = self.ctx.enqueue_create_buffer[DType.uint8](Int(py=size))
            buf.enqueue_fill(0)
            self.bufs.append(buf^)
        for dim in dims:
            self.dims.append(Int(py=dim))

    @staticmethod
    def py_init(out self: Self, args: PythonObject, kwargs: PythonObject) raises:
        """`Model(sizes, dims)`."""
        if len(args) != 2:
            raise Error("expected the buffer sizes and the symbolic dimensions")
        self = Self(args[0], args[1])

    def __deinit__(deinit self):
        # A launch may still be running, and it reads the buffers through raw addresses.
        try:
            self.ctx.synchronize()
        except e:
            abort(String("the last run failed: ", e))

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Model(", len(self.bufs), " buffers)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def write(py_self: PythonObject, i: PythonObject, address: PythonObject) raises -> PythonObject:
        """Fills buffer `i` from host memory. The caller keeps that memory alive until the
        next `synchronize`."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var source = _host_ptr(address)
        self_ptr[].ctx.enqueue_copy(self_ptr[].bufs[Int(py=i)], source)
        return Python.none()

    @staticmethod
    def read(py_self: PythonObject, i: PythonObject, address: PythonObject) raises -> PythonObject:
        """Copies buffer `i` to host memory, which is valid after the next `synchronize`."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var target = _host_ptr(address)
        self_ptr[].ctx.enqueue_copy(target, self_ptr[].bufs[Int(py=i)])
        return Python.none()

    @staticmethod
    def add_param(
        py_self: PythonObject, size: PythonObject, address: PythonObject
    ) raises -> PythonObject:
        """Uploads the next input of `init`."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var buf = self_ptr[].ctx.enqueue_create_buffer[DType.uint8](Int(py=size))
        self_ptr[].ctx.enqueue_copy(buf, _host_ptr(address))
        self_ptr[].ctx.synchronize()
        self_ptr[].params.append(buf^)
        return Python.none()

    @staticmethod
    def share_param(py_self: PythonObject, i: PythonObject) raises -> PythonObject:
        """Makes buffer `i`, which the graph reads too, the next input of `init`."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var buf = self_ptr[].bufs[Int(py=i)].copy()
        self_ptr[].params.append(buf^)
        return Python.none()

    @staticmethod
    def prepare(py_self: PythonObject) raises -> PythonObject:
        """Derives weights and builds the launch tables. Call once, when the weights are in."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        Self.Graph.init(self_ptr[].params, self_ptr[].bufs, self_ptr[].dims)
        self_ptr[].params.clear()
        self_ptr[].prepared = Self.Graph.prepare(
            self_ptr[].ctx, self_ptr[].bufs, self_ptr[].dims
        )
        self_ptr[].ctx.synchronize()
        return Python.none()

    @staticmethod
    def launch(py_self: PythonObject, separate: PythonObject) raises -> PythonObject:
        """Starts one run."""
        var self_ptr = py_self.downcast_value_ptr[Self]()
        if not self_ptr[].prepared:
            raise Error("launch before prepare")
        Self.Graph.launch(
            self_ptr[].ctx, self_ptr[].prepared.value(), self_ptr[].dims, Bool(py=separate)
        )
        return Python.none()

    @staticmethod
    def synchronize(py_self: PythonObject) raises -> PythonObject:
        """Waits for everything started so far."""
        py_self.downcast_value_ptr[Self]()[].ctx.synchronize()
        return Python.none()


def _host_ptr(address: PythonObject) raises -> MutPointer[UInt8, MutAnyOrigin]:
    return MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=address))


def python_module[Graph: Megakernel](name: StaticString) -> PythonObject:
    """The body of `PyInit_<name>`."""
    comptime M = Model[Graph]
    try:
        var module = PythonModuleBuilder(name)
        _ = (
            module.add_type[M]("Model")
            .def_py_init[M.py_init]()
            .def_method[M.write]("write")
            .def_method[M.read]("read")
            .def_method[M.add_param]("add_param")
            .def_method[M.share_param]("share_param")
            .def_method[M.prepare]("prepare")
            .def_method[M.launch]("launch")
            .def_method[M.synchronize]("synchronize")
        )
        return module.finalize()
    except e:
        abort(String("failed to create the module: ", e))
