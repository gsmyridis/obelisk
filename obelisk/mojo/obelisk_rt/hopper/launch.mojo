"""Launch tables.

A model has hundreds of TMA descriptors and buffers, more than kernel parameters can hold.
They sit in two tables in device memory instead, in the order the Task families use them, so
that a loop over layers only advances two cursors.
"""

from std.os import abort
from std.sys import size_of
from max.gpu.host import DeviceAttribute, DeviceBuffer, DeviceContext


comptime DESCRIPTOR_BYTES = 128


@always_inline
def slot_ptr[
    dtype: DType
](slots: MutPointer[UInt64, MutAnyOrigin], i: Int) -> MutPointer[Scalar[dtype], MutAnyOrigin]:
    """Address `i` of the table: a buffer, or the first counter of an Event family."""
    return slots.unsafe_bitcast[MutPointer[Scalar[dtype], MutAnyOrigin]]()[unsafe_offset=i]


struct PreparedLaunch(Movable):
    """Everything a launch reads besides the caller's buffers, built once and reused each step.

    It holds addresses of the caller's buffers but does not keep them alive.
    """

    var descs: DeviceBuffer[DType.uint8]
    """TMA descriptors."""
    var slots: DeviceBuffer[DType.uint64]
    """Addresses of buffers and Event families."""
    var events: DeviceBuffer[DType.uint32]
    """The counters of every Event family. Zeroed before each launch."""
    var arena: DeviceBuffer[DType.uint8]
    """The intermediate tensors."""
    var arena_used: Int
    var event_starts: List[Int]
    """Where each Event family's counters start in `events`."""
    var counters_used: Int
    var num_ctas: Int

    def __init__(
        out self,
        ctx: DeviceContext,
        num_descs: Int,
        num_slots: Int,
        num_counters: Int,
        arena_bytes: Int,
        max_ctas: Int,
    ) raises:
        self.descs = ctx.enqueue_create_buffer[DType.uint8](max(num_descs, 1) * DESCRIPTOR_BYTES)
        self.slots = ctx.enqueue_create_buffer[DType.uint64](max(num_slots, 1))
        self.events = ctx.enqueue_create_buffer[DType.uint32](max(num_counters, 1))
        self.arena = ctx.enqueue_create_buffer[DType.uint8](max(arena_bytes, 1))
        self.arena_used = 0
        self.event_starts = List[Int]()
        self.counters_used = 0
        # Tasks are striped over CTAs and waiters spin, so every CTA must be resident at once.
        self.num_ctas = min(
            max_ctas, ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        )


    @no_inline
    def add_tensor[
        dtype: DType
    ](mut self, mut tensors: List[DeviceBuffer[dtype]], len: Int):
        """Takes the next `len` elements of the arena and appends them to `tensors`."""
        var start = self.arena_used // size_of[dtype]()
        self.arena_used += tensor_bytes(len, size_of[dtype]())
        try:
            tensors.append(self.arena.create_sub_buffer[dtype](start, len))
        except e:
            abort(String("intermediate tensor outside the arena: ", e))

    @no_inline
    def add_events(mut self, count: Int):
        """Takes the counters of the next Event family."""
        self.event_starts.append(self.counters_used)
        self.counters_used += event_counters(count)

    @no_inline
    def add_scratch(mut self, len: Int, elem_bytes: Int) -> UInt64:
        """Reserves `len * elem_bytes` bytes in `arena` and returns its device address."""
        var addr = address_of(self.arena, self.arena_used)
        self.arena_used += tensor_bytes(len, elem_bytes)
        return addr

    @no_inline
    def alloc_events(mut self, count: Int) -> UInt64:
        """Reserves `count` Event counters and returns the address of the first."""
        var start = self.counters_used
        self.counters_used += event_counters(count)
        return address_of(self.events, start)

    @no_inline
    def event_address(self, family: Int) -> UInt64:
        return address_of(self.events, self.event_starts[family])


def tensor_bytes(len: Int, elem_bytes: Int) -> Int:
    """Arena space of a tensor. Tensors start at multiples of 256 bytes."""
    return align_up(len * elem_bytes, 256)


def event_counters(count: Int) -> Int:
    """Counters reserved for an Event family. Families start on their own cache line, so that
    signals to one do not slow the SMs that spin on another."""
    return align_up(count, 32)


def align_up(n: Int, to: Int) -> Int:
    return (n + to - 1) // to * to


@no_inline
def address_of[dtype: DType](buf: DeviceBuffer[dtype], offset: Int = 0) -> UInt64:
    return UInt64(Int(buf.unsafe_ptr().unsafe_offset(offset)))
