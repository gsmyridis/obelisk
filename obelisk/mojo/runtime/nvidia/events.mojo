"""Events: the counters in GPU memory that order Tasks across SMs.

A Task that finishes a tile *signals*: it adds one to the Event's counter. A Task that reads the
tile *waits* until the counter reaches the Event's trigger count. The trigger count is known at
compile time, and the host zeroes the counters before each launch, so an Event needs no reset
and no other state.

A counter alone orders nothing but itself. For the reader to see the tile, two more things hold:

1. The signal is a *release* and the wait an *acquire*, at GPU scope. Whatever the signalling
   CTA wrote before the signal is visible to the waiting CTA after the wait.
2. TMA copies go through the *async proxy*, a path to memory that release and acquire do not
   cover: they order the generic proxy, which ordinary loads and stores use. A proxy fence on
   each side ties the two together. After a TMA store, `wait_store_visible` has to run before the
   signal. `event_wait_acquire` ends with a fence, so TMA loads can follow it directly.

    producer SM                         consumer SM
    TMA store, commit_group             event_wait_acquire
    wait_store_visible                    ld.acquire until counter >= trigger
      wait_group 0                        fence.proxy.async.global
      fence.proxy.async.global          TMA load
    event_signal_release
      atom.add.release
"""

from std.sys._assembly import inlined_assembly
from max.gpu.memory import fence_async_view_proxy, fence_mbarrier_init
from max.gpu.sync import cp_async_bulk_wait_group

comptime _POLL_INTERVAL_NS = UInt32(64)
"""The pause between two polls of an Event that has not triggered. Not tuned: nothing records
why it is 64."""


@inline(.always)
def event_signal_release(counters: MutPointer[UInt32, _], idx: Int):
    """Adds one to `counters[idx]`, after everything this CTA stored before is visible.

    One thread per Task calls this. Stores of other threads count as before if a `barrier()`
    came in between. TMA stores do not: call `wait_store_visible` first.
    """
    event_signal_release_add(counters, idx, UInt32(1))


@inline(.always)
def event_signal_release_add(counters: MutPointer[UInt32, _], idx: Int, delta: UInt32):
    """Adds `delta` to `counters[idx]`, after everything this CTA stored before is visible."""
    _ = inlined_assembly[
        "atom.add.release.gpu.u32 $0, [$1], $2;",
        UInt32,
        constraints="=r,l,r",
        has_side_effect=True,
    ](counters.unsafe_offset(idx), delta)


@inline(.always)
def event_wait_acquire(counters: MutPointer[UInt32, _], idx: Int, trigger: UInt32):
    """Spins until `counters[idx] >= trigger`. Later loads of this thread, TMA loads included,
    see what the signalling Tasks wrote."""
    var counter = counters.unsafe_offset(idx)
    while True:
        var count = inlined_assembly[
            "ld.acquire.gpu.u32 $0, [$1];",
            UInt32,
            constraints="=r,l",
            has_side_effect=True,
        ](counter)
        if count >= trigger:
            break
        # SMs that wait for later layers poll the L2 cache for a long time. Pausing between
        # polls leaves its ports to the SMs that have work.
        inlined_assembly[
            "nanosleep.u32 $0;",
            NoneType,
            constraints="r",
            has_side_effect=True,
        ](_POLL_INTERVAL_NS)
    _fence_async_global()


@inline(.always)
def fence_new_mbarriers():
    """Makes mbarriers that this thread initialized visible to TMA, which completes them through the
    async proxy. Call before the `barrier()` that lets other threads use them.

    Without it, a load that starts right after the `barrier()` may complete the mbarrier that was at
    this address before, and whoever waits for the new one waits forever.
    """
    fence_mbarrier_init()
    fence_async_view_proxy()


@inline(.always)
def wait_store_read():
    """Blocks until this thread's committed TMA stores have read their SMEM source, so the SMEM
    page can be reused without waiting for global memory visibility or a proxy fence."""
    cp_async_bulk_wait_group[0, read=True]()


@inline(.always)
def wait_store_visible():
    """Blocks until this thread's committed TMA stores have reached global memory, and orders
    them before a signal that follows.

    `read=False` matters: `wait_group.read` returns once the *source* in SMEM has been read, so
    a signal after it could let a consumer load stale data.
    """
    cp_async_bulk_wait_group[0, read=False]()
    _fence_async_global()


@inline(.always)
def dim_trigger_count[interior: UInt32, tail: UInt32](coord: Int, bound: Int) -> UInt32:
    """One dimension's factor of a trigger count, where the last Event of the dimension covers
    fewer producer Tasks than the others.

    Parameters:
        interior: The factor of every Event but the last.
        tail: The factor of the last.

    Args:
        coord: The Event's coordinate in the dimension.
        bound: The number of Events in the dimension.
    """
    if coord == bound - 1:
        return tail
    return interior


@inline(.always)
def _fence_async_global():
    """Orders generic-proxy and async-proxy accesses to global memory."""
    inlined_assembly[
        "fence.proxy.async.global;",
        NoneType,
        constraints="",
        has_side_effect=True,
    ]()
