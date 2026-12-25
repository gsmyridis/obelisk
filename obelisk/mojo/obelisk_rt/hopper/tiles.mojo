"""Which SM computes which tile, and which thread holds which element of it."""

from max.gpu.primitives import warp


# =======================================================================
# L2-Aware 2D Tile Rasterization (Grouped-M Swizzle)
# =======================================================================


@always_inline
def swizzle_grid_2d[
    group_m: Int
](task_idx: Int, grid_m: Int, grid_n: Int) -> Tuple[Int, Int]:
    """Maps linear `task_idx` to `(ti, tj)` in grouped-M order for L2 reuse."""
    var num_in_group = group_m * grid_n
    var group_id = task_idx // num_in_group
    var first_m = group_id * group_m
    var rem_m = grid_m - first_m
    var cur_group_m = group_m if rem_m >= group_m else rem_m
    var in_group = task_idx - group_id * num_in_group
    var ti = first_m + (in_group % cur_group_m)
    var tj = in_group // cur_group_m
    return (ti, tj)


# =======================================================================
# WGMMA (m64nNk16 f32) Register Fragments
# =======================================================================


@always_inline
def wgmma_fragment_coord[
    frag: Int
](m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Tuple[Int, Int]:
    """Row and column, within the `[BM, BN]` tile, of accumulator register `frag`.

    The PTX ISA gives lane `4 g + p` of a warp the columns `8 c + 2 p + {0, 1}` of rows `g`
    and `g + 8`; `frag` counts those four values first, then the column chunks `c`.
    """
    comptime col = (frag // 4) * 8 + (frag & 1)
    comptime row_in_warp = ((frag >> 1) & 1) * 8
    var lane = tid_in_wg & 31
    var row_base = (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 5) * 16
    return (row_base + (lane >> 2) + row_in_warp, col + (lane & 3) * 2)


# =======================================================================
# Row Sums of the Left Operand
#
# While the WGMMAs run, the same threads sum `f(A[m, :])`. Each warp covers the 16 rows whose
# products it holds, two lanes per row, so the result only ever has to move within the warp.
# =======================================================================


@always_inline
def row_sum_row(m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Int:
    """The row of the tile that this thread sums half of."""
    return (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 1)


@always_inline
def half_row_offset[
    BM: Int, panel_elems: Int, vec: Int
](row: Int, tid_in_wg: Int) -> Int:
    """Element offset of the `vec`-th 16-byte vector of this thread's half of `row`.

    A K-major page is a stack of 128-byte wide panels of `BM` rows. `SWIZZLE_128B` only
    permutes 16-byte chunks within a panel row, which leaves the sum over the row unchanged,
    so the page is read as if it were not swizzled.
    """
    comptime panel = vec // 4
    comptime in_half = (vec % 4) * (panel_elems // 8)
    return (panel * BM + row) * panel_elems + (tid_in_wg & 1) * (panel_elems // 2) + in_half


@always_inline
def row_sum_lane(row_in_warp: Int) -> Int:
    """A lane that holds the sum of the warp's row `row_in_warp` once both halves are added."""
    return 2 * row_in_warp


@always_inline
def share_row_sum(half: Float32, tid_in_wg: Int) -> SIMD[DType.float32, 2]:
    """Adds the two halves of each row and returns the sums of the two rows this thread
    holds products for (see `wgmma_fragment_coord`)."""
    var full = half + warp.shuffle_xor(half, UInt32(1))
    var row = (tid_in_wg & 31) >> 2
    return SIMD[DType.float32, 2](
        warp.shuffle_idx(full, UInt32(row_sum_lane(row))),
        warp.shuffle_idx(full, UInt32(row_sum_lane(row + 8))),
    )
