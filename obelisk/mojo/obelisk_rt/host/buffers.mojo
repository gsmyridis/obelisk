"""Device buffers as host code handles them."""

from std.os import abort
from std.sys import size_of
from max.gpu.host import DeviceBuffer

comptime Buffers = List[DeviceBuffer[DType.uint8]]
"""The buffers of a graph, by position. They differ in dtype, so they are kept as bytes."""


@no_inline
def buffer_as[dtype: DType](bufs: Buffers, i: Int) -> DeviceBuffer[dtype]:
    """Buffer `i` with its own dtype. It shares the memory of `bufs[i]`."""
    try:
        return bufs[i].create_sub_buffer[dtype](0, len(bufs[i]) // size_of[dtype]())
    except e:
        abort(String("buffer ", i, ": ", e))


struct FirstError(Movable):
    """Collects the errors of many calls, to raise the first one once.

    A call that can raise gets a path that destroys everything alive at that point. Emitted
    host code makes a few calls per layer, and hundreds of such paths take Mojo minutes to
    compile. So those calls record their error here instead.
    """

    var error: Optional[Error]

    def __init__(out self):
        self.error = None

    @no_inline
    def record(mut self, var error: Error):
        if not self.error:
            self.error = error^

    @no_inline
    def check(mut self) raises:
        """Raises the first recorded error, if there is one."""
        if self.error:
            raise self.error.take()

    @no_inline
    def check_count(mut self, what: StaticString, count: Int, expected: Int):
        """Rejects the wrong number of buffers or sizes."""
        if count != expected:
            self.record(Error(String("expected ", expected, " ", what, ", got ", count)))

    @no_inline
    def check_buffer(
        mut self, name: StaticString, num_bytes: Int, rows: Int, cols: Int, elem_bytes: Int
    ):
        """Rejects a buffer whose length or row pitch does not match its tensor shape."""
        if rows <= 0 or cols <= 0:
            self.record(Error(String(name) + ": every dimension must be positive"))
        self.check_length(name, num_bytes, rows * cols, elem_bytes)
        if (cols * elem_bytes) % 16 != 0:
            self.record(
                Error(String(name) + ": TMA needs a row pitch that is a multiple of 16 bytes")
            )

    @no_inline
    def check_length(
        mut self, name: StaticString, num_bytes: Int, num_elems: Int, elem_bytes: Int
    ):
        """Rejects a buffer whose length does not match its tensor shape."""
        if num_bytes != num_elems * elem_bytes:
            self.record(
                Error(
                    String(name) + ": buffer holds " + String(num_bytes)
                    + " bytes but its shape needs " + String(num_elems * elem_bytes)
                )
            )


@no_inline
def read_as_f32[dtype: DType](buf: DeviceBuffer[dtype]) raises -> List[Float32]:
    """Copies `buf` to a host list of `Float32`."""
    var out = List[Float32](length=len(buf), fill=0.0)
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            out[i] = host[i].cast[DType.float32]()
    return out^


@no_inline
def write_from_f32[dtype: DType](values: List[Float32], buf: DeviceBuffer[dtype]) raises:
    """Copies a host list into `buf`, rounding to its dtype."""
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            host[i] = values[i].cast[dtype]()


@no_inline
def try_read_as_f32[
    dtype: DType
](mut errors: FirstError, buf: DeviceBuffer[dtype]) -> List[Float32]:
    """`read_as_f32`, or an empty list and a recorded error."""
    try:
        return read_as_f32(buf)
    except e:
        errors.record(e^)
        return List[Float32]()


@no_inline
def try_write_from_f32[
    dtype: DType
](mut errors: FirstError, values: List[Float32], buf: DeviceBuffer[dtype]):
    """`write_from_f32`, or a recorded error."""
    try:
        write_from_f32(values, buf)
    except e:
        errors.record(e^)
