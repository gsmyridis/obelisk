"""Tests of the parts of `obelisk_rt` that run on any host.

Each says which mistake it catches. `test_engine.py` runs this file.
"""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from obelisk_rt.hopper import (
    dim_trigger_count,
    half_row_offset,
    row_sum_lane,
    summed_row,
    grouped_task_coord,
    wgmma_fragment_coord,
)
from obelisk_rt.testing import (
    assert_rows_close,
    reference_matmul_row,
    sample_rows,
)


# =======================================================================
# hopper: which Task and which thread computes what
# =======================================================================


def test_every_tile_has_one_task() raises:
    """A slip in the last band of rows, which is smaller, would compute a tile twice and leave
    another out."""
    comptime GRID_M = 10  # one band of 8 rows, one of 2
    comptime GRID_N = 4
    var seen = List[Int](length=GRID_M * GRID_N, fill=0)
    for task in range(GRID_M * GRID_N):
        var tile = grouped_task_coord[8](task, GRID_M, GRID_N)
        # Checked one by one: a column past the end would land in the next row unnoticed.
        assert_true(tile[1] < GRID_N)
        seen[tile[0] * GRID_N + tile[1]] += 1
    for n in seen:
        assert_equal(n, 1)


def test_only_the_last_event_has_the_tail_count() raises:
    """A trigger count that is too high never triggers, and one that is too low lets a
    consumer read a tile that is not written yet."""
    assert_equal(dim_trigger_count[2, 1](2, 4), 2)
    assert_equal(dim_trigger_count[2, 1](3, 4), 1)


def test_wgmma_fragments_cover_the_tile_once() raises:
    """A wrong register-to-element map would store products at the wrong place of the tile. Here
    a tile of 256x64 is covered by two warpgroups with two WGMMAs each."""
    comptime BM = 256
    comptime BN = 64
    var seen = List[Int](length=BM * BN, fill=0)
    for wg in range(2):
        for tid in range(128):
            for m_iter in range(2):
                comptime for frag in range(BN // 2):
                    var at = wgmma_fragment_coord[frag](m_iter, 2, wg, tid)
                    seen[at[0] * BN + at[1]] += 1
    for n in seen:
        assert_equal(n, 1)


def test_row_sums_cover_the_page_and_reach_their_products() raises:
    """Each element of A is summed once, into the row it belongs to, and the lanes a thread
    fetches its sums from hold the rows of its products. A slip here would scale a row by
    another row's norm."""
    comptime BM = 256
    comptime BK = 128
    comptime PANEL = 64  # bf16 elements in 128 bytes
    comptime VEC = 8
    var seen = List[Int](length=BM * BK, fill=0)
    for wg in range(2):
        for tid in range(128):
            for m_iter in range(2):
                var row = summed_row(m_iter, 2, wg, tid)
                comptime for vec in range(BK // (2 * VEC)):
                    var at = half_row_offset[BM, PANEL, vec](row, tid)
                    assert_equal((at // PANEL) % BM, row)
                    for e in range(VEC):
                        seen[at + e] += 1

                var warp_start = tid - tid % 32
                comptime for half in range(2):
                    var product_row = wgmma_fragment_coord[2 * half](m_iter, 2, wg, tid)[0]
                    var src = warp_start + row_sum_lane((tid % 32) // 4 + 8 * half)
                    assert_equal(summed_row(m_iter, 2, wg, src), product_row)
                    # `shuffle_xor(1)` adds the other half of the same row.
                    assert_equal(summed_row(m_iter, 2, wg, src ^ 1), product_row)
    for n in seen:
        assert_equal(n, 1)


# =======================================================================
# testing: a reference or comparison that is wrong hides wrong kernels
# =======================================================================


def test_reference_matmul_strides() raises:
    """With `[2, 3] @ [3, 2]`, swapping K and N changes the result."""
    var a: List[Float32] = [1, 2, 3, -1, 0, 1]
    var b: List[Float32] = [1, 2, 3, 4, 5, -6]
    assert_equal(reference_matmul_row(a, b, 3, 2, 0), [Float32(22), Float32(-8)])
    assert_equal(reference_matmul_row(a, b, 3, 2, 1), [Float32(4), Float32(-8)])


def test_assert_rows_close_rejects_nan_and_wrong_values() raises:
    """NaN must fail: a `diff > max` style check silently accepts it."""
    var expected: List[Float32] = [1, 1]
    assert_rows_close("ok", [Float32(1), Float32(1.001)], expected, 2, [0], 1e-2)
    with assert_raises():
        assert_rows_close("nan", [Float32(1), Float32(0) / Float32(0)], expected, 2, [0], 1e-2)
    with assert_raises():
        assert_rows_close("off", [Float32(1), Float32(2)], expected, 2, [0], 1e-2)


def test_sample_rows_includes_last_row() raises:
    """The last row is where a wrong tail tile shows."""
    var rows = sample_rows(1000, 8)
    assert_equal(len(rows), 8)
    assert_equal(rows[7], 999)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
