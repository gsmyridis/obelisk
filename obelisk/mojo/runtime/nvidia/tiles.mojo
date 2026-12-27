"""Which Task computes which tile, and which thread holds which element of it.

Threads of a warpgroup are numbered `tid_in_wg` in `0..128`, warps have 32 lanes, and the 64 rows
of one WGMMA are divided among the four warps of a warpgroup, 16 consecutive rows each. An
output tile of `BM` rows is covered by `num_wgs` warpgroups with `BM / 64 / num_wgs` WGMMAs each,
dealt out in turn: WGMMA `m_iter` of warpgroup `wg_idx` starts at row `(m_iter * num_wgs +
wg_idx) * 64`.
"""

from max.gpu.primitives import warp


# =======================================================================
# Task order
# =======================================================================


@inline(.always)
def grouped_task_coord[group_m: Int](task_idx: Int, grid_m: Int, grid_n: Int) -> Tuple[Int, Int]:
    """The tile `(ti, tj)` of Task `task_idx`, for a grid of `grid_m` by `grid_n` tiles.

    SMs take Tasks by number, so nearby numbers run at the same time. Tiles are numbered in
    bands of `group_m` rows, column by column within a band. `group_m` rows of A and a few
    columns of B are then in use at once, and are read from L2 instead of HBM. The last band has
    the rows that are left.

    With `group_m = 2` and a grid of 3 by 3, the Tasks of the tiles are

        0 2 4
        1 3 5
        6 7 8
    """
    var num_in_group = UInt(group_m * grid_n)
    var group_id = Int(UInt(task_idx) // num_in_group)
    var first_m = group_id * group_m
    var rem_m = grid_m - first_m
    var cur_group_m = UInt(group_m if rem_m >= group_m else rem_m)
    var in_group = UInt(task_idx) - UInt(group_id) * num_in_group
    var ti = first_m + Int(in_group % cur_group_m)
    var tj = Int(in_group // cur_group_m)
    return (ti, tj)


# =======================================================================
# Accumulator registers of a WGMMA (m64nNk16, f32)
# =======================================================================


@inline(.always)
def wgmma_fragment_coord[
    frag: Int
](m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Tuple[Int, Int]:
    """The row and column, within the `[BM, BN]` tile, of accumulator register `frag`.

    The PTX ISA gives lane `4 g + p` of a warp the columns `8 c + 2 p + {0, 1}` of rows `g`
    and `g + 8`. `frag` counts those four values first, then the column chunks `c`.
    """
    comptime col = (frag // 4) * 8 + (frag & 1)
    comptime row_in_warp = ((frag >> 1) & 1) * 8
    var lane = tid_in_wg & 31
    var row_base = (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 5) * 16
    return (row_base + (lane >> 2) + row_in_warp, col + (lane & 3) * 2)


# =======================================================================
# Row sums of the left operand
#
# While the WGMMAs run, the same threads sum `f(A[m, :])`. Each warp covers the 16 rows whose
# products it holds, two lanes per row, so the result only ever has to move within the warp.
# =======================================================================


@inline(.always)
def summed_row(m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Int:
    """The row of the tile that this thread sums half of."""
    return (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 1)


@inline(.always)
def half_row_offset[BM: Int, panel_elems: Int, vec: Int](row: Int, tid_in_wg: Int) -> Int:
    """The element offset of the `vec`-th 16-byte vector of this thread's half of `row`.

    A K-major page is a stack of 128-byte wide panels of `BM` rows. `SWIZZLE_128B` only
    permutes 16-byte chunks within a panel row, which leaves the sum over the row unchanged,
    so the page is read as if it were not swizzled.

    Parameters:
        BM: The rows of the page.
        panel_elems: Elements in 128 bytes.
        vec: Counts this thread's vectors: four per panel, so half of each panel row.
    """
    comptime panel = vec // 4
    comptime in_half = (vec % 4) * (panel_elems // 8)
    return (panel * BM + row) * panel_elems + (tid_in_wg & 1) * (panel_elems // 2) + in_half


@inline(.always)
def share_row_sum(half: Float32, tid_in_wg: Int) -> SIMD[.float32, 2]:
    """Adds the two halves of each row and returns the sums of the two rows this thread
    holds products for (see `wgmma_fragment_coord`)."""
    var full = half + warp.shuffle_xor(half, UInt32(1))
    var row = (tid_in_wg & 31) >> 2
    return SIMD[.float32, 2](
        warp.shuffle_idx(full, UInt32(row_sum_lane(row))),
        warp.shuffle_idx(full, UInt32(row_sum_lane(row + 8))),
    )


@inline(.always)
def row_sum_lane(row_in_warp: Int) -> Int:
    """A lane that holds the sum of the warp's row `row_in_warp` once both halves are added."""
    return 2 * row_in_warp
