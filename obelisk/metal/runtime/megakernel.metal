// The megakernel: one dispatch that runs all kernels of a graph.
//
// A program is a list of stages, each a kernel and its buffers. Every core has one threadgroup, which
// goes through the whole list. Where a stage needs the result of an earlier one, all cores wait for each
// other. That replaces the end of a dispatch, a barrier, and the start of the next one.
//
// **Progress.** Metal does not promise that all threadgroups of a dispatch run at the same time, which
// waiting needs. They do on every GPU we know, because there is one for each core, but nothing here
// relies on it for more than speed: a wait gives up after `MAX_POLLS`. Then the kernel ends on all cores,
// and the engine sees in `finished` that the run failed.
//
// **Visibility.** What one core writes and another reads is written through `coherent(device)` pointers,
// and there is a fence on both sides of each wait.

/// Buffers of a kernel at most. `obelisk/metal/megakernel.py` lays out stages, so it has the same number.
constant constexpr uint MAX_ARGS = 12;

struct Stage {
    /// The number of the kernel, or `END_OF_PROGRAM`.
    uint id;
    uint num_simdgroups;
    /// Whether all stages before this one have to be done.
    uint waits;
    uint unused;
    /// The addresses of its buffers.
    ulong args[MAX_ARGS];
};

constant constexpr uint END_OF_PROGRAM = ~0u;

/// Times that a lane reads the progress of a core before it gives up.
constant constexpr uint MAX_POLLS = 1000000;

/// Words between the progress of two cores, so that each has a cache line of its own.
constant constexpr uint PROGRESS_STRIDE = 32;

/// Runs one of the kernels of the graph. This is what the compiler emits.
static void run_kernel(uint id, device const ulong* args, threadgroup float* shared, Place at);

/// Waits until all cores have called this `step` times, and returns whether they have. A core that
/// gave up never gets to the next step, so the others give up there.
static bool wait_for_cores(
    coherent(device) device atomic_uint* progress, uint step, threadgroup uint& arrived, Place at
) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (at.simdgroup == 0) {
        if (at.lane == 0) {
            atomic_store_explicit(
                &progress[at.threadgroup_index * PROGRESS_STRIDE], step, memory_order_relaxed
            );
        }
        bool all = true;
        for (uint core = at.lane; core < at.num_threadgroups && all; core += LANES) {
            uint polls = 0;
            // The difference is signed because the number of steps wraps around at some time.
            while (int(atomic_load_explicit(&progress[core * PROGRESS_STRIDE], memory_order_relaxed) - step) < 0) {
                if (++polls == MAX_POLLS) {
                    all = false;
                    break;
                }
            }
        }
        all = simd_all(all);
        if (at.lane == 0) arrived = all;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return arrived;
}

/// `progress` has the number of steps of each core over all runs, and after the last core whether a run
/// has failed. `finished` counts the cores that got to the end of this run.
kernel void megakernel(
    device const Stage* stage [[buffer(0)]],
    coherent(device) device atomic_uint* progress [[buffer(1)]],
    device atomic_uint* finished [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    PLACE_PARAMS
) {
    threadgroup uint arrived;
    Place at = PLACE;
    device atomic_uint* failed = (device atomic_uint*)&progress[num_threadgroups * PROGRESS_STRIDE];
    // Runs that were started before the host saw the failure would compute with its results.
    if (atomic_load_explicit(failed, memory_order_relaxed) != 0) return;
    uint step = atomic_load_explicit(&progress[threadgroup_index * PROGRESS_STRIDE], memory_order_relaxed);
    for (; stage->id != END_OF_PROGRAM; ++stage) {
        if (stage->waits && !wait_for_cores(progress, ++step, arrived, at)) {
            atomic_store_explicit(failed, 1, memory_order_relaxed);
            return;
        }
        at.num_simdgroups = stage->num_simdgroups;
        run_kernel(stage->id, stage->args, shared, at);
    }
    if (simdgroup == 0 && lane == 0) atomic_fetch_add_explicit(finished, 1, memory_order_relaxed);
}
