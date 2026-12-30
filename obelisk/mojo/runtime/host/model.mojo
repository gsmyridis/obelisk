"""The Python module of a graph.

Emitted code describes its graph with a `GraphProgram`. Everything else that running it from
Python takes is the same for every graph, and lives here: the module has one class,
`LoadedGraph`. `obelisk/engine.py` is its only caller and calls it in this order:

    graph = module.LoadedGraph(sizes, dims)     allocates zeroed buffers
    graph.write(i, address)                     uploads weights and fixed inputs
    graph.add_param(size, address)              the inputs of the init step, in order,
    graph.share_param(i)                        uploaded or taken from the buffers
    graph.prepare()                             runs the init step, builds the launch tables
    graph.add_host_buffer(size)                 host memory for the inputs and results of runs
    graph.add_marker()                          a place in the queue that can be waited for
    graph.write(...); graph.copy(i, j); graph.launch(separate); graph.read(...); graph.mark(m)
    graph.wait(m)                               waits for the run that ended with `mark(m)`
    graph.kernels(separate)                     what the driver made of the kernels, any time
    graph.records_shape(); graph.read_records(address); graph.synchronize()
                                                the Task records of the last launch, if the
                                                graph was emitted with `profile`

Copies and launches run in the order they were started and only `add_param`, `prepare`, `wait` and
`synchronize` wait for them. That holds for copies only if their host memory is from
`add_host_buffer`: CUDA may wait for the queue to copy any other. Host memory is passed as an address, because `engine.py` checks
the size and dtype of every array before it gets here; nothing here can.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceEvent, DeviceFunction, HostBuffer

from .buffers import Buffers


struct KernelResources(Copyable):
    """What a built kernel takes per thread, as the driver reports it.

    Registers are allocated when the driver assembles the PTX, so nothing before that can tell
    whether a kernel stayed within its budget.
    """

    var name: String
    var registers: Int
    """Per thread at launch, before `setmaxnreg` moves any."""
    var local_bytes: Int
    """Local memory. Emitted kernels declare none, so any of it holds spilled registers."""

    def __init__(out self, var name: String, kernel: DeviceFunction) raises:
        """Asks the driver about `kernel`."""
        self.name = name^
        self.registers = kernel.get_attribute(.NUM_REGS)
        self.local_bytes = kernel.get_attribute(.LOCAL_SIZE_BYTES)


@fieldwise_init
struct TaskRecords(Copyable):
    """The Task records of a run. `runtime.nvidia.records` says what they contain."""

    var words: DeviceBuffer[.uint64]
    var num_sms: Int
    """`words` has a part of the same size for each of these."""


trait GraphProgram:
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
        """Starts one run: as one megakernel, or as `separate` kernels, one per Task family."""
        ...

    @staticmethod
    def kernels(ctx: DeviceContext, separate: Bool) raises -> List[KernelResources]:
        """Returns what each kernel that `launch` starts takes."""
        ...

    @staticmethod
    def records(prepared: Self.Prepared) raises -> TaskRecords:
        """Returns the Task records that the last run wrote. Graphs emitted without `profile`
        have none."""
        raise Error("emitted without `profile`, so there are no Task records")


struct LoadedGraph[Graph: GraphProgram](Movable, Writable):
    """A graph with the device buffers it runs on."""

    comptime Ptr = Pointer[Self, MutUnsafeAnyOrigin]
    """How Python's `self` arrives. `def_method` accepts no other type of pointer."""

    var ctx: DeviceContext[]
    var bufs: Buffers
    """The inputs, weights, state and outputs of the graph, in its order."""
    var params: Buffers
    """The inputs of `init`, held only until it has run."""
    var host_bufs: List[HostBuffer[.uint8]]
    """What `add_host_buffer` returned the addresses of."""
    var markers: List[DeviceEvent]
    var dims: List[Int]
    """The sizes of the symbolic dimensions."""
    var prepared: Optional[Self.Graph.Prepared]

    def __init__(out self, sizes: PythonObject, dims: PythonObject) raises:
        """Allocates a zeroed buffer for each size in bytes."""
        self.ctx = DeviceContext()
        self.bufs = Buffers()
        self.params = Buffers()
        self.host_bufs = List[HostBuffer[.uint8]]()
        self.markers = List[DeviceEvent]()
        self.dims = List[Int]()
        self.prepared = None
        for size in sizes:
            var buf = self.ctx.enqueue_create_buffer[.uint8](Int(py=size))
            buf.enqueue_fill(0)
            self.bufs.append(buf^)
        for dim in dims:
            self.dims.append(Int(py=dim))

    @staticmethod
    def py_init(out self: Self, args: PythonObject, kwargs: PythonObject) raises:
        """`LoadedGraph(sizes, dims)`."""
        if len(args) != 2:
            raise Error("expected the buffer sizes and the symbolic dimensions")
        self = Self(args[0], args[1])

    def __deinit__(deinit self):
        # A launch may still be running, and it reads the buffers through raw addresses.
        try:
            self.ctx.synchronize()
        except e:
            abort(String(t"the last run failed: {e}"))

    def write_to(self, mut writer: Some[Writer]):
        writer.write("LoadedGraph(", len(self.bufs), " buffers)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def write(self_ptr: Self.Ptr, i: PythonObject, address: PythonObject) raises:
        """Fills buffer `i` from host memory. The caller keeps that memory alive until the
        next `synchronize`."""
        var source = _host_ptr(address)
        self_ptr[].ctx.enqueue_copy(self_ptr[].bufs[Int(py=i)], source)

    @staticmethod
    def read(self_ptr: Self.Ptr, i: PythonObject, address: PythonObject) raises:
        """Copies buffer `i` to host memory, which is valid after the next `synchronize`."""
        var target = _host_ptr(address)
        self_ptr[].ctx.enqueue_copy(target, self_ptr[].bufs[Int(py=i)])

    @staticmethod
    def copy(self_ptr: Self.Ptr, source: PythonObject, target: PythonObject) raises:
        """Copies buffer `source` to buffer `target`, which has the same size."""
        ref bufs = self_ptr[].bufs
        self_ptr[].ctx.enqueue_copy(bufs[Int(py=target)], bufs[Int(py=source)])

    @staticmethod
    def add_host_buffer(self_ptr: Self.Ptr, size: PythonObject) raises -> PythonObject:
        """Allocates host memory that lives as long as the graph, and returns its address."""
        var buf = self_ptr[].ctx.enqueue_create_host_buffer[.uint8](Int(py=size))
        self_ptr[].ctx.synchronize()
        var address = Int(buf.unsafe_ptr())
        self_ptr[].host_bufs.append(buf^)
        return address

    @staticmethod
    def add_marker(self_ptr: Self.Ptr) raises -> PythonObject:
        """Returns the number of a new marker."""
        self_ptr[].markers.append(self_ptr[].ctx.create_event())
        return len(self_ptr[].markers) - 1

    @staticmethod
    def mark(self_ptr: Self.Ptr, marker: PythonObject) raises:
        """Puts `marker` behind everything started so far."""
        self_ptr[].ctx.stream().record_event(self_ptr[].markers[Int(py=marker)])

    @staticmethod
    def wait(self_ptr: Self.Ptr, marker: PythonObject) raises:
        """Waits for everything started before the last `mark(marker)`."""
        self_ptr[].markers[Int(py=marker)].synchronize()

    @staticmethod
    def add_param(self_ptr: Self.Ptr, size: PythonObject, address: PythonObject) raises:
        """Uploads the next input of `init`."""
        var buf = self_ptr[].ctx.enqueue_create_buffer[.uint8](Int(py=size))
        self_ptr[].ctx.enqueue_copy(buf, _host_ptr(address))
        self_ptr[].ctx.synchronize()
        self_ptr[].params.append(buf^)

    @staticmethod
    def share_param(self_ptr: Self.Ptr, i: PythonObject) raises:
        """Makes buffer `i`, which the graph reads too, the next input of `init`."""
        var buf = self_ptr[].bufs[Int(py=i)].copy()
        self_ptr[].params.append(buf^)

    @staticmethod
    def prepare(self_ptr: Self.Ptr) raises:
        """Derives weights and builds the launch tables. Call once, when the weights are in."""
        Self.Graph.init(self_ptr[].params, self_ptr[].bufs, self_ptr[].dims)
        self_ptr[].params.clear()
        self_ptr[].prepared = Self.Graph.prepare(self_ptr[].ctx, self_ptr[].bufs, self_ptr[].dims)
        self_ptr[].ctx.synchronize()

    @staticmethod
    def launch(self_ptr: Self.Ptr, separate: PythonObject) raises:
        """Starts one run."""
        guard case .some(ref prepared) = self_ptr[].prepared else:
            raise Error("launch before prepare")
        Self.Graph.launch(self_ptr[].ctx, prepared, self_ptr[].dims, Bool(py=separate))

    @staticmethod
    def kernels(self_ptr: Self.Ptr, separate: PythonObject) raises -> PythonObject:
        """Returns a list of `(name, registers, local_bytes)`."""
        var all = Python.list()
        for kernel in Self.Graph.kernels(self_ptr[].ctx, Bool(py=separate)):
            all.append(Python.tuple(kernel.name, kernel.registers, kernel.local_bytes))
        return all

    @staticmethod
    def records_shape(self_ptr: Self.Ptr) raises -> PythonObject:
        """Returns the number of SMs and of the 64-bit words that each has for records."""
        var records = Self._records(self_ptr)
        return Python.tuple(records.num_sms, len(records.words) // records.num_sms)

    @staticmethod
    def read_records(self_ptr: Self.Ptr, address: PythonObject) raises:
        """Copies the Task records to host memory, which is valid after the next
        `synchronize`."""
        var target = _host_ptr(address).unsafe_bitcast[UInt64]()
        self_ptr[].ctx.enqueue_copy(target, Self._records(self_ptr).words)

    @staticmethod
    def _records(self_ptr: Self.Ptr) raises -> TaskRecords:
        guard case .some(ref prepared) = self_ptr[].prepared else:
            raise Error("there are no Task records before `prepare`")
        return Self.Graph.records(prepared)

    @staticmethod
    def synchronize(self_ptr: Self.Ptr) raises:
        """Waits for everything started so far."""
        self_ptr[].ctx.synchronize()


def _host_ptr(address: PythonObject) raises -> MutPointer[UInt8, MutUntrackedOrigin]:
    return {unsafe_from_address = Int(py=address)}


def python_module[Graph: GraphProgram](name: StaticString) -> PythonObject:
    """The body of `PyInit_<name>`."""
    comptime Loaded = LoadedGraph[Graph]
    try:
        var module = PythonModuleBuilder(name)
        _ = (
            module.add_type[Loaded]("LoadedGraph")
            .def_py_init[Loaded.py_init]()
            .def_method[Loaded.write]("write")
            .def_method[Loaded.read]("read")
            .def_method[Loaded.copy]("copy")
            .def_method[Loaded.add_host_buffer]("add_host_buffer")
            .def_method[Loaded.add_marker]("add_marker")
            .def_method[Loaded.mark]("mark")
            .def_method[Loaded.wait]("wait")
            .def_method[Loaded.add_param]("add_param")
            .def_method[Loaded.share_param]("share_param")
            .def_method[Loaded.prepare]("prepare")
            .def_method[Loaded.launch]("launch")
            .def_method[Loaded.kernels]("kernels")
            .def_method[Loaded.records_shape]("records_shape")
            .def_method[Loaded.read_records]("read_records")
            .def_method[Loaded.synchronize]("synchronize")
        )
        return module.finalize()
    except e:
        # Python calls `PyInit_<name>` through C, which cannot raise.
        abort(String(t"failed to create the module: {e}"))
