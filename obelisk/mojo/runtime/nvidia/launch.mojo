"""Launch tables: what a megakernel reads besides the buffers themselves.

A model has hundreds of TMA descriptors and buffers, more than kernel parameters can hold. They
sit in two tables in device memory instead: `descs` holds the descriptors, and `addresses` holds
where buffers and Events start. Both list their entries in the order in which the Task families
use them, so a kernel keeps one cursor into each and only ever moves it forward.

The host fills the tables once (`LaunchState`) and every launch reuses them. Only `pointer_at`
runs on the GPU.

Several Task families refer to the same intermediate tensor or Event family. `add_tensor` and
`add_events` therefore keep what they reserve in a list, where it is found again by its number in
the graph. Both reserve from one buffer each, whose size the constructor needs up front. Emitted
code adds it up with `tensor_bytes` and `event_counters`, which round the same way.
"""

from std.math import align_up
from std.os import abort
from std.sys import size_of
from max.gpu.host import DeviceAttribute, DeviceBuffer, DeviceContext

from .records import record_words

comptime DESCRIPTOR_BYTES = 128
"""The size of a TMA descriptor. The hardware wants them at multiples of 64 bytes, which a
packed table that starts at the beginning of a device buffer gives."""

comptime _TENSOR_ALIGNMENT = 256
"""Where tensors start in the arena. It is a multiple of what their users need: 16 bytes for
TMA, the vector size for aligned loads, and the element size for sub-buffers. Nothing records
why it is 256 and not less."""

comptime _COUNTERS_PER_CACHE_LINE = 32
"""An L2 cache line has 128 bytes, a counter 4."""


# =======================================================================
# On the GPU
# =======================================================================


@inline(.always)
def pointer_at[
    dtype: DType
](addresses: MutPointer[UInt64, MutAnyOrigin], i: Int) -> MutPointer[Scalar[dtype], MutAnyOrigin]:
    """Address `i` of the table: a buffer, or the first counter of an Event family."""
    return addresses.unsafe_bitcast[MutPointer[Scalar[dtype], MutAnyOrigin]]()[unsafe_offset=i]


# =======================================================================
# On the host
# =======================================================================


struct LaunchState(Movable):
    """The launch tables and the memory they refer to, built once and reused by every run.

    It holds addresses of the caller's buffers but does not keep them alive.
    """

    var descs: DeviceBuffer[.uint8]
    """TMA descriptors."""
    var addresses: DeviceBuffer[.uint64]
    """Addresses of buffers and Event families."""
    var events: DeviceBuffer[.uint32]
    """The counters of every Event family. Emitted code zeroes them before each launch."""
    var arena: DeviceBuffer[.uint8]
    """Intermediate tensors."""
    var arena_used: Int
    """Bytes of `arena` handed out so far."""
    var event_starts: List[Int]
    """Where the counters of each Event family start in `events`."""
    var counters_used: Int
    """Counters of `events` handed out so far."""
    var num_ctas: Int
    """CTAs to launch: one per SM, up to the number the graph was compiled for."""
    var records: DeviceBuffer[.uint64]
    """Task records, one part per CTA. Empty unless the graph was emitted with `profile`, and then
    emitted code zeroes them before each launch."""

    def __init__(
        out self,
        ctx: DeviceContext,
        num_descs: Int,
        num_addresses: Int,
        num_counters: Int,
        arena_bytes: Int,
        max_ctas: Int,
    ) raises:
        """Allocates the tables, the counters and the arena.

        Args:
            ctx: The device.
            num_descs: TMA descriptors in the table.
            num_addresses: Addresses in the table.
            num_counters: The sum of `event_counters` over all Event families.
            arena_bytes: The sum of `tensor_bytes` over all tensors.
            max_ctas: The SMs the graph was compiled for.
        """
        # A graph may have none of one kind. `max` keeps its buffer from being empty.
        self.descs = ctx.enqueue_create_buffer[.uint8](max(num_descs, 1) * DESCRIPTOR_BYTES)
        self.addresses = ctx.enqueue_create_buffer[.uint64](max(num_addresses, 1))
        self.events = ctx.enqueue_create_buffer[.uint32](max(num_counters, 1))
        self.arena = ctx.enqueue_create_buffer[.uint8](max(arena_bytes, 1))
        self.arena_used = 0
        self.event_starts = List[Int]()
        self.counters_used = 0
        self.records = ctx.enqueue_create_buffer[.uint64](0)
        # Tasks are striped over CTAs and waiters spin, so every CTA must be resident at once.
        self.num_ctas = min(
            max_ctas, ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        )

    @inline(.never)
    def add_tensor[dtype: DType](mut self, mut tensors: List[DeviceBuffer[dtype]], len: Int):
        """Reserves an intermediate tensor of `len` elements and appends it to `tensors`."""
        var start = self._take_arena(len, size_of[dtype]())
        try:
            tensors.append(self.arena.create_sub_buffer[dtype](start // size_of[dtype](), len))
        except e:
            abort(String(t"intermediate tensor outside the arena: {e}"))

    @inline(.never)
    def add_events(mut self, count: Int):
        """Reserves the counters of the next Event family. See `event_address`."""
        self.event_starts.append(self._take_counters(count))

    @inline(.never)
    def event_address(self, family: Int) -> UInt64:
        """The address of the first counter of the `family`-th `add_events`."""
        return device_address(self.events, self.event_starts[family])

    def reserve_records(mut self, ctx: DeviceContext, tasks_per_sm: Int) raises:
        """Allocates the Task records of CTAs that run at most `tasks_per_sm` Tasks each."""
        self.records = ctx.enqueue_create_buffer[.uint64](
            self.num_ctas * record_words(tasks_per_sm)
        )

    def words_per_sm(self) -> Int:
        """The size of one CTA's part of `records`."""
        return len(self.records) // self.num_ctas

    # On the GPU a buffer is only an address, so nothing there would notice a tensor or a counter
    # outside of what was allocated. Too small a size is a mistake of the emitter, not of the caller,
    # so it aborts.

    def _take_arena(mut self, num_elems: Int, elem_bytes: Int) -> Int:
        """Returns the byte offset of the next free part of the arena, and takes it."""
        var start = self.arena_used
        self.arena_used += tensor_bytes(num_elems, elem_bytes)
        if self.arena_used > len(self.arena):
            abort(String(t"the arena has {len(self.arena)} bytes, but {self.arena_used} are used"))
        return start

    def _take_counters(mut self, count: Int) -> Int:
        """Returns the index of the next free counter, and takes `count` from there."""
        var start = self.counters_used
        self.counters_used += event_counters(count)
        if self.counters_used > len(self.events):
            abort(
                String(t"there are {len(self.events)} counters, but {self.counters_used} are used")
            )
        return start


def tensor_bytes(len: Int, elem_bytes: Int) -> Int:
    """The arena space of a tensor, padding included."""
    return align_up(len * elem_bytes, _TENSOR_ALIGNMENT)


def event_counters(count: Int) -> Int:
    """The counters reserved for an Event family of `count`, padding included.

    Families start on their own cache line, so that signals to one do not slow the SMs that spin
    on another. Counters within a family do share lines.
    """
    return align_up(count, _COUNTERS_PER_CACHE_LINE)


@inline(.never)
def device_address[dtype: DType](buf: DeviceBuffer[dtype], offset: Int = 0) -> UInt64:
    """The device address of element `offset` of `buf`."""
    return UInt64(Int(buf.unsafe_ptr().unsafe_offset(offset)))
