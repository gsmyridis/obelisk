"""Events: counters in GPU memory that order tasks across SMs."""

from std.sys._assembly import inlined_assembly
from max.gpu.sync import cp_async_bulk_wait_group


@always_inline
def wait_store_visible():
    """Blocks until this thread's committed TMA stores have reached global memory.

    `wait_group.read` only retires the shared-memory *source* reads, so signalling
    an Event after it would let a consumer load stale data. The proxy fence orders
    the async-proxy writes ahead of the generic-proxy release that follows.
    """
    cp_async_bulk_wait_group[0, read=False]()
    fence_async_global()


@always_inline
def fence_async_global():
    """Orders generic-proxy and async-proxy (TMA) accesses to global memory."""
    inlined_assembly[
        "fence.proxy.async.global;",
        NoneType,
        constraints="",
        has_side_effect=True,
    ]()


@always_inline
def event_signal_release(
    ev_ptr: MutPointer[UInt32, MutAnyOrigin], idx: Int
):
    """Releases prior GPU-scope stores and atomically increments `ev_ptr[idx]`."""
    var slot = ev_ptr.unsafe_offset(idx)
    _ = inlined_assembly[
        "atom.add.release.gpu.u32 $0, [$1], $2;",
        UInt32,
        constraints="=r,l,r",
        has_side_effect=True,
    ](slot, UInt32(1))


@always_inline
def event_wait_acquire(
    ev_ptr: MutPointer[UInt32, MutAnyOrigin], idx: Int, trigger: UInt32
):
    """Acquire-spins until `ev_ptr[idx] >= trigger`, then orders later TMA loads after it."""
    var slot = ev_ptr.unsafe_offset(idx)
    while True:
        var val = inlined_assembly[
            "ld.acquire.gpu.u32 $0, [$1];",
            UInt32,
            constraints="=r,l",
            has_side_effect=True,
        ](slot)
        if val >= trigger:
            break
        # Back off so idle SMs waiting on later layers do not saturate L2 crossbar ports.
        inlined_assembly[
            "nanosleep.u32 $0;",
            NoneType,
            constraints="r",
            has_side_effect=True,
        ](UInt32(64))
    fence_async_global()


@always_inline
def dim_trigger_with_tail[
    interior: UInt32, tail: UInt32
](coord: Int, bound: Int) -> UInt32:
    """Returns `tail` on the final Event coordinate `bound - 1`, else `interior`."""
    if coord == bound - 1:
        return tail
    return interior
