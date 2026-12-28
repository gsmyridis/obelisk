"""Device buffers as host code handles them.

A graph's buffers have different dtypes and there can be hundreds, so emitted code takes them as
one list of byte buffers (`Buffers`) and gives each its dtype where it is used (`buffer_as`). It
checks their sizes first, because on the GPU a buffer is only an address.

**Compile time shapes this file.** Emitted host code makes a few calls per buffer. A call that can
raise gets a path that destroys everything alive at that point, and hundreds of such paths take
Mojo minutes to compile. So these functions are not inlined and do not raise: they record what
went wrong in a `DeferredError`, which raises once at the end.
"""

from std.os import abort
from std.sys import size_of
from max.gpu.host import DeviceBuffer

comptime Buffers = List[DeviceBuffer[.uint8]]
"""The buffers of a graph, by position, as bytes."""


# =======================================================================
# Errors
# =======================================================================


struct DeferredError(Movable):
    """Remembers the first of many errors, to raise it once. See the top of this file."""

    var error: Optional[Error]

    def __init__(out self):
        self.error = None

    @inline(.never)
    def record(mut self, var error: Error):
        """Keeps `error`, unless there was one before it."""
        if not self.error:
            self.error = error^

    @inline(.never)
    def raise_if_any(mut self) raises:
        """Raises the first recorded error, if there is one."""
        if self.error:
            raise self.error.take()

    @inline(.never)
    def check_count(mut self, what: StaticString, count: Int, expected: Int):
        """Rejects the wrong number of buffers or sizes."""
        if count != expected:
            self.record(Error(t"expected {expected} {what}, got {count}"))

    @inline(.never)
    def check_buffer(
        mut self, name: StaticString, num_bytes: Int, rows: Int, cols: Int, elem_bytes: Int
    ):
        """Rejects a buffer that TMA cannot copy as a `[rows, cols]` tensor: one that has another
        length, or whose rows do not start at multiples of 16 bytes."""
        if rows <= 0 or cols <= 0:
            self.record(Error(t"{name}: every dimension must be positive"))
        self.check_length(name, num_bytes, rows * cols, elem_bytes)
        if (cols * elem_bytes) % 16 != 0:
            self.record(Error(t"{name}: TMA needs a row pitch that is a multiple of 16 bytes"))

    @inline(.never)
    def check_length(mut self, name: StaticString, num_bytes: Int, num_elems: Int, elem_bytes: Int):
        """Rejects a buffer whose length does not match its tensor shape."""
        if num_bytes != num_elems * elem_bytes:
            self.record(
                Error(
                    t"{name}: buffer holds {num_bytes} bytes but its shape needs"
                    t" {num_elems * elem_bytes}"
                )
            )


# =======================================================================
# Typed access
# =======================================================================


@inline(.never)
def buffer_as[dtype: DType](bufs: Buffers, i: Int) -> DeviceBuffer[dtype]:
    """Buffer `i` with its own dtype. It shares the memory of `bufs[i]`."""
    try:
        return bufs[i].create_sub_buffer[dtype](0, len(bufs[i]) // size_of[dtype]())
    except e:
        abort(String(t"buffer {i}: {e}"))


@inline(.never)
def read_as_f32[dtype: DType](buf: DeviceBuffer[dtype]) raises -> List[Float32]:
    """Copies `buf` to a host list of `Float32`."""
    # Not `map_to_host`, which copies the buffer back to the device at the end, changed or not.
    var ctx = buf.context()
    var host = ctx.enqueue_create_host_buffer[dtype](len(buf))
    buf.enqueue_copy_to(host)
    ctx.synchronize()
    var out = List[Float32](length=len(buf), fill=0.0)
    for i in range(len(buf)):
        out[i] = host[i].cast[.float32]()
    return out^


@inline(.never)
def write_from_f32[dtype: DType](values: List[Float32], buf: DeviceBuffer[dtype]) raises:
    """Copies a host list into `buf`, rounding to its dtype.

    Raises:
        If the two have different lengths.
    """
    if len(values) != len(buf):
        raise Error(t"cannot write {len(values)} values to a buffer of {len(buf)}")
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            host[i] = values[i].cast[dtype]()


@inline(.never)
def try_read_as_f32[
    dtype: DType
](mut errors: DeferredError, buf: DeviceBuffer[dtype]) -> List[Float32]:
    """`read_as_f32`, or an empty list and a recorded error."""
    try:
        return read_as_f32(buf)
    except e:
        errors.record(e^)
        return List[Float32]()


@inline(.never)
def try_write_from_f32[
    dtype: DType
](mut errors: DeferredError, values: List[Float32], buf: DeviceBuffer[dtype]):
    """`write_from_f32`, or a recorded error."""
    try:
        write_from_f32(values, buf)
    except e:
        errors.record(e^)
