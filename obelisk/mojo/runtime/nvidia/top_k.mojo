"""Top-k softmax: the largest elements of each row and a softmax over them alone, as the router of a
mixture of experts needs them.

One warp computes a row. Its lanes keep the row in registers, and find the `k` elements one after
the other, each through a reduction over the warp.
"""

from std.math import ceildiv, exp
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from ..scalar import widen
from .aligned import load_aligned, store_aligned
from .argmax import keep_better

comptime _LOG2_WARP_SIZE = 5


@inline(.always)
def top_k_softmax_rows[
    dtype: DType, cols: Int, k: Int, num_warps: Int, first_warp: Int
](
    logits: MutPointer[Scalar[dtype], _],
    probs: MutPointer[Float32, _],
    indices: MutPointer[Int32, _],
    row_start: Int,
    row_end: Int,
    tid: Int,
):
    """Writes the positions of the `k` largest elements of `logits[r, :]` to `indices[r, :]`, the
    largest first, and the softmax over them to `probs[r, :]`, for `r` in `row_start..row_end`.

    Of equal elements the first comes first. Every thread of the CTA calls this, and it ends with a
    `barrier()`.

    Parameters:
        dtype: The dtype of the logits.
        cols: The length of a row.
        k: How many elements to find. At most one per lane of a warp.
        num_warps: How many warps compute.
        first_warp: The first of them.

    Args:
        logits: The rows to search, `[_, cols]`.
        probs: The softmax, `[_, k]`.
        indices: The positions, `[_, k]`.
        row_start: The first row of this Task.
        row_end: The end of its rows, exclusive.
        tid: The index of the calling thread in the CTA.
    """
    comptime assert k <= WARP_SIZE and k <= cols, "each lane holds one of the k elements"
    comptime per_lane = ceildiv(cols, WARP_SIZE)
    var lane = tid % WARP_SIZE
    var worker = tid // WARP_SIZE - first_warp
    if worker >= 0 and worker < num_warps:
        for r in range(row_start + worker, row_end, num_warps):
            var values = StaticTuple[Float32, per_lane](fill=0)
            comptime for i in range(per_lane):
                if i * WARP_SIZE + lane < cols:
                    values[i] = widen(load_aligned[1](logits, r * cols + i * WARP_SIZE + lane))

            # What was found last. All that follows is smaller, or as large and further back.
            var last = Float32.max
            var last_index = Int32(-1)
            var peak = Float32(0)
            var total = Float32(0)
            var own_weight = Float32(0)
            var own_index = Int32(0)
            comptime for j in range(k):
                var best = Float32.min
                var index = Int32(cols)
                comptime for i in range(per_lane):
                    var at = Int32(i * WARP_SIZE + lane)
                    var value = values[i]
                    var is_left = value < last or (value == last and at > last_index)
                    if at < Int32(cols) and is_left:
                        keep_better(best, index, value, at)
                comptime for bit in range(_LOG2_WARP_SIZE):
                    keep_better(
                        best,
                        index,
                        warp.shuffle_xor(best, UInt32(1 << bit)),
                        warp.shuffle_xor(index, UInt32(1 << bit)),
                    )
                comptime if j == 0:
                    peak = best
                var weight = exp(best - peak)
                total += weight
                if lane == j:
                    own_weight = weight
                    own_index = index
                last = best
                last_index = index
            if lane < k:
                store_aligned[1](probs, r * k + lane, own_weight / total)
                store_aligned[1](indices, r * k + lane, own_index)
    barrier()
