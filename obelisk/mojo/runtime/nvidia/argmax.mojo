"""Argmax: the index of the largest element of each row.

A row is scanned by all computing threads together, a vector at a time. Three reductions then
narrow the result down: the elements of a thread's best vector, the lanes of a warp (through
shuffles), and the warps (through SMEM, by thread 0 of the computing warps).

Ties go to the lower index at every step, so the result does not depend on how many threads
share the row.
"""

from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from .aligned import load_aligned

comptime _LOG2_WARP_SIZE = 5


@inline(.always)
def argmax_rows[
    dtype: DType, width: Int, num_warps: Int, first_warp: Int, vecs_per_step: Int
](
    logits: MutPointer[Scalar[dtype], _],
    dst: MutPointer[Int32, _],
    smem_val: MutPointer[Float32, _, address_space=AddressSpace.shared],
    smem_idx: MutPointer[Int32, _, address_space=AddressSpace.shared],
    row_start: Int,
    row_end: Int,
    cols: Int,
    tid: Int,
):
    """Writes the index of the largest element of `logits[r, :]` to `dst[r]`, for `r` in
    `row_start..row_end`.

    Every thread of the CTA calls this, and it ends with a `barrier()`.

    Parameters:
        dtype: The dtype of the logits.
        width: Elements loaded at a time. Must divide `cols`.
        num_warps: How many warps compute.
        first_warp: The first of them.
        vecs_per_step: Vectors a thread loads before it uses the first, which hides the
            latency of HBM.

    Args:
        logits: The rows to search, `[_, cols]`.
        dst: One index per row.
        smem_val: Room for the best value of each computing warp.
        smem_idx: Room for its index.
        row_start: The first row of this Task.
        row_end: The end of its rows, exclusive.
        cols: The length of a row.
        tid: The index of the calling thread in the CTA.
    """
    comptime workers = num_warps * WARP_SIZE
    var worker = tid - first_warp * WARP_SIZE
    var active = worker >= 0 and worker < workers
    var lane = tid % WARP_SIZE
    for r in range(row_start, row_end):
        if active:
            var row = logits.unsafe_offset(r * cols)
            var num_vecs = cols // width
            # The scan only tracks the best vector. Its best element is found once, afterwards.
            var top = Float32.min
            var best_vec = 0
            var i = worker
            while i < num_vecs:
                var vecs = StaticTuple[SIMD[dtype, width], vecs_per_step](
                    fill=SIMD[dtype, width](0.0)
                )
                comptime for u in range(vecs_per_step):
                    if i + u * workers < num_vecs:
                        vecs[u] = load_aligned[width](row, (i + u * workers) * width)
                comptime for u in range(vecs_per_step):
                    if i + u * workers < num_vecs:
                        var vec_max = vecs[u].cast[.float32]().reduce_max()
                        if vec_max > top:
                            top = vec_max
                            best_vec = i + u * workers
                i += vecs_per_step * workers

            var best = top
            var index = Int32(best_vec * width)
            var vec = load_aligned[width](row, best_vec * width).cast[.float32]()
            # From the back, so that the first of equal elements is the last one written.
            comptime for e in range(width):
                comptime back = width - 1 - e
                if vec[back] == best:
                    index = Int32(best_vec * width + back)
            comptime for bit in range(_LOG2_WARP_SIZE):
                _keep_better(
                    best,
                    index,
                    warp.shuffle_xor(best, UInt32(1 << bit)),
                    warp.shuffle_xor(index, UInt32(1 << bit)),
                )
            if lane == 0:
                smem_val[unsafe_offset=worker // WARP_SIZE] = best
                smem_idx[unsafe_offset=worker // WARP_SIZE] = index
        barrier()
        if worker == 0:
            var best = smem_val[unsafe_offset=0]
            var index = smem_idx[unsafe_offset=0]
            for i in range(1, num_warps):
                _keep_better(best, index, smem_val[unsafe_offset=i], smem_idx[unsafe_offset=i])
            dst[unsafe_offset=r] = index
        barrier()


@inline(.always)
def argmax_rows_split[
    dtype: DType, width: Int, num_warps: Int, first_warp: Int, vecs_per_step: Int, num_splits: Int
](
    logits: MutPointer[Scalar[dtype], _],
    partial_vals: MutPointer[Float32, _],
    partial_idxs: MutPointer[Int32, _],
    smem_val: MutPointer[Float32, _, address_space=AddressSpace.shared],
    smem_idx: MutPointer[Int32, _, address_space=AddressSpace.shared],
    r: Int,
    cols: Int,
    split_idx: Int,
    tid: Int,
):
    """First phase of Split-Argmax: scans slice `split_idx` of row `r` and stores its best
    `(value, index)` pair to `partial_vals[r * num_splits + split_idx]` and `partial_idxs`.

    Every thread of the CTA calls this, and it ends with a `barrier()`.
    """
    comptime workers = num_warps * WARP_SIZE
    var worker = tid - first_warp * WARP_SIZE
    var active = worker >= 0 and worker < workers
    var lane = tid % WARP_SIZE
    var num_vecs = cols // width
    var slice_vecs = (num_vecs + num_splits - 1) // num_splits
    var start = split_idx * slice_vecs
    var end = min(start + slice_vecs, num_vecs)
    if start >= end:
        if worker == 0:
            var out_at = r * num_splits + split_idx
            partial_vals[unsafe_offset=out_at] = Float32.min
            partial_idxs[unsafe_offset=out_at] = Int32(cols)
        barrier()
        return

    if active:
        var row = logits.unsafe_offset(r * cols)
        var top = Float32.min
        var best_vec = start
        var found = False
        var i = start + worker
        while i < end:
            var vecs = StaticTuple[SIMD[dtype, width], vecs_per_step](fill=SIMD[dtype, width](0.0))
            comptime for u in range(vecs_per_step):
                if i + u * workers < end:
                    vecs[u] = load_aligned[width](row, (i + u * workers) * width)
            comptime for u in range(vecs_per_step):
                if i + u * workers < end:
                    var vec_max = vecs[u].cast[.float32]().reduce_max()
                    if not found or vec_max > top:
                        top = vec_max
                        best_vec = i + u * workers
                        found = True
            i += vecs_per_step * workers

        var best = Float32.min
        var index = Int32(cols)
        if found:
            best = top
            index = Int32(best_vec * width)
            var vec = load_aligned[width](row, best_vec * width).cast[.float32]()
            comptime for e in range(width):
                comptime back = width - 1 - e
                if vec[back] == best:
                    index = Int32(best_vec * width + back)
        comptime for bit in range(_LOG2_WARP_SIZE):
            _keep_better(
                best,
                index,
                warp.shuffle_xor(best, UInt32(1 << bit)),
                warp.shuffle_xor(index, UInt32(1 << bit)),
            )
        if lane == 0:
            smem_val[unsafe_offset=worker // WARP_SIZE] = best
            smem_idx[unsafe_offset=worker // WARP_SIZE] = index
    barrier()
    if worker == 0:
        var best = smem_val[unsafe_offset=0]
        var index = smem_idx[unsafe_offset=0]
        for i in range(1, num_warps):
            _keep_better(best, index, smem_val[unsafe_offset=i], smem_idx[unsafe_offset=i])
        var out_at = r * num_splits + split_idx
        partial_vals[unsafe_offset=out_at] = best
        partial_idxs[unsafe_offset=out_at] = index
    barrier()


@inline(.always)
def argmax_rows_merge[
    first_warp: Int, num_splits: Int
](
    partial_vals: MutPointer[Float32, _],
    partial_idxs: MutPointer[Int32, _],
    dst: MutPointer[Int32, _],
    r: Int,
    tid: Int,
):
    """Second phase of Split-Argmax: reduces `num_splits` partial pairs for row `r` in one warp
    and writes the winning column index to `dst[r]`.

    Every thread of the CTA calls this, and it ends with a `barrier()`.
    """
    var lane = tid % WARP_SIZE
    if tid // WARP_SIZE == first_warp:
        var base = r * num_splits
        var best = Float32.min
        var index = Int32(0x7FFFFFFF)
        var i = lane
        while i < num_splits:
            _keep_better(
                best,
                index,
                partial_vals[unsafe_offset=base + i],
                partial_idxs[unsafe_offset=base + i],
            )
            i += WARP_SIZE
        comptime for bit in range(_LOG2_WARP_SIZE):
            _keep_better(
                best,
                index,
                warp.shuffle_xor(best, UInt32(1 << bit)),
                warp.shuffle_xor(index, UInt32(1 << bit)),
            )
        if lane == 0:
            dst[unsafe_offset=r] = index
    barrier()


@inline(.always)
def _keep_better(mut value: Float32, mut index: Int32, other_value: Float32, other_index: Int32):
    """Replaces the candidate `(value, index)` if the other is larger, or as large and earlier."""
    if other_value > value or (other_value == value and other_index < index):
        value = other_value
        index = other_index
