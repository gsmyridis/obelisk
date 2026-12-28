"""Gather: copies the rows of a table that a list of indices names.

One row is copied at a time, by all computing threads together: thread `i` takes vectors `i`,
`i + num_threads`, and so on, so the loads of a warp are consecutive and coalesce.
"""

from max.gpu import WARP_SIZE
from max.gpu.sync import barrier

from .aligned import load_aligned, store_aligned


@inline(.always)
def gather_rows[
    dtype: DType, idx_dtype: DType, width: Int, num_warps: Int, first_warp: Int
](
    table: MutPointer[Scalar[dtype], _],
    indices: MutPointer[Scalar[idx_dtype], _],
    dst: MutPointer[Scalar[dtype], _],
    row_start: Int,
    row_end: Int,
    cols: Int,
    tid: Int,
):
    """Copies `table[indices[r], :]` to `dst[r, :]` for `r` in `row_start..row_end`.

    Every thread of the CTA calls this, and it ends with a `barrier()`.

    Parameters:
        dtype: The dtype of the table.
        idx_dtype: The dtype of the indices.
        width: Elements copied at a time. Must divide `cols`.
        num_warps: How many warps copy.
        first_warp: The first of them.

    Args:
        table: The rows to choose from, `[_, cols]`.
        indices: One row number per result row. They are not checked against the table.
        dst: The result, `[_, cols]`.
        row_start: The first result row of this Task.
        row_end: The end of its result rows, exclusive.
        cols: The length of a row.
        tid: The index of the calling thread in the CTA.
    """
    var worker = tid - first_warp * WARP_SIZE
    if worker >= 0 and worker < num_warps * WARP_SIZE:
        for r in range(row_start, row_end):
            var src = Int(indices[unsafe_offset=r]) * cols
            var c = worker * width
            while c < cols:
                store_aligned[width](dst, r * cols + c, load_aligned[width](table, src + c))
                c += num_warps * WARP_SIZE * width
    barrier()
