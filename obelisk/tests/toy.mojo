"""A graph written by hand against `runtime`, which runs on any GPU.

`y = total * w * scale`, where `total` is state that `x` is added to on every run, and `scale`
is `gain + w`, which the init step computes. Run as `separate` kernels, `y` is negated, so that a
test can tell which of the two was launched.
"""

from std.python import PythonObject
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from runtime.host import (
    Buffers,
    GraphProgram,
    KernelResources,
    TaskRecords,
    buffer_as,
    python_module,
    read_as_f32,
    write_from_f32,
)

comptime F32 = DType.float32
comptime Ptr = MutPointer[Float32, MutAnyOrigin]


def step(x: Ptr, w: Ptr, scale: Ptr, total: Ptr, y: Ptr, sign: Float32):
    var i = global_idx.x
    total[unsafe_offset=i] += x[unsafe_offset=i]
    y[unsafe_offset=i] = sign * total[unsafe_offset=i] * w[unsafe_offset=i] * scale[unsafe_offset=i]


struct Program(GraphProgram):
    comptime Prepared = Buffers

    @staticmethod
    def init(params: Buffers, bufs: Buffers, dims: List[Int]) raises:
        # `w` is an input of the megakernel too, so it is shared rather than uploaded twice.
        var gain = read_as_f32(buffer_as[F32](params, 0))
        var w = read_as_f32(buffer_as[F32](params, 1))
        for i in range(dims[0]):
            gain[i] += w[i]
        write_from_f32(gain, buffer_as[F32](bufs, 2))

    @staticmethod
    def prepare(ctx: DeviceContext, bufs: Buffers, dims: List[Int]) raises -> Buffers:
        return bufs.copy()

    @staticmethod
    def launch(ctx: DeviceContext, mut prepared: Buffers, dims: List[Int], separate: Bool) raises:
        ctx.enqueue_function[step](
            buffer_as[F32](prepared, 0),
            buffer_as[F32](prepared, 1),
            buffer_as[F32](prepared, 2),
            buffer_as[F32](prepared, 3),
            buffer_as[F32](prepared, 4),
            Float32(-1 if separate else 1),
            grid_dim=1,
            block_dim=dims[0],
        )

    @staticmethod
    def kernels(ctx: DeviceContext, separate: Bool) raises -> List[KernelResources]:
        # Only the driver of an NVIDIA GPU can tell.
        return []

    @staticmethod
    def records(prepared: Buffers) raises -> TaskRecords:
        # The state, as if two SMs had written it.
        return TaskRecords(buffer_as[DType.uint64](prepared, 3), num_sms=2)


@export
def PyInit_toy() abi("C") -> PythonObject:
    return python_module[Program]("toy")
