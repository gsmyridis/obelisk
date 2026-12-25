"""Unit tests of the parts of `obelisk_rt` that run on any host.

`test_engine.py` runs this file.
"""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from obelisk_rt.hopper import (
    dim_trigger_with_tail,
    half_row_offset,
    row_sum_lane,
    row_sum_row,
    swizzle_grid_2d,
    wgmma_fragment_coord,
)
from obelisk_rt.testing import (
    assert_rows_close,
    count_substring,
    reference_matmul_row,
    sample_rows,
)


def test_swizzle_grid_2d_bijection_and_tail_group() raises:
    """Every `(ti, tj)` in `grid_m x grid_n` (including partial tail group) is visited once."""
    var grid_m = 10
    var grid_n = 4
    var total = grid_m * grid_n
    var seen = List[Int]()
    for _ in range(total):
        seen.append(0)

    for idx in range(total):
        var coords = swizzle_grid_2d[8](idx, grid_m, grid_n)
        var ti = coords[0]
        var tj = coords[1]
        assert_true(ti >= 0 and ti < grid_m)
        assert_true(tj >= 0 and tj < grid_n)
        var flat = ti * grid_n + tj
        seen[flat] += 1

    for i in range(total):
        assert_equal(seen[i], 1)


def test_dim_trigger_with_tail() raises:
    assert_equal(dim_trigger_with_tail[UInt32(2), UInt32(1)](0, 4), UInt32(2))
    assert_equal(dim_trigger_with_tail[UInt32(2), UInt32(1)](2, 4), UInt32(2))
    assert_equal(dim_trigger_with_tail[UInt32(2), UInt32(1)](3, 4), UInt32(1))


def test_count_substring() raises:
    var sample = String("wgmma.mma_async foo wgmma.mma_async bar")
    assert_equal(count_substring(sample, "wgmma.mma_async"), 2)
    assert_equal(count_substring(sample, ".local "), 0)


def test_reference_matmul_row_non_square() raises:
    """A 2x3 @ 3x2 product catches swapped K/N strides."""
    var a: List[Float32] = [1, 2, 3, -1, 0, 1]
    var b: List[Float32] = [1, 2, 3, 4, 5, -6]
    assert_equal(reference_matmul_row(a, b, 3, 2, 0), [Float32(22), Float32(-8)])
    assert_equal(reference_matmul_row(a, b, 3, 2, 1), [Float32(4), Float32(-8)])


def test_wgmma_fragments_cover_the_tile_once() raises:
    """Two warpgroups with two 64-row MMAs each own every element of a 256x64 tile once."""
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
                var row = row_sum_row(m_iter, 2, wg, tid)
                comptime for vec in range(BK // (2 * VEC)):
                    var at = half_row_offset[BM, PANEL, vec](row, tid)
                    assert_equal((at // PANEL) % BM, row)
                    for e in range(VEC):
                        seen[at + e] += 1

                var warp_start = tid - tid % 32
                comptime for half in range(2):
                    var product_row = wgmma_fragment_coord[2 * half](m_iter, 2, wg, tid)[0]
                    var src = warp_start + row_sum_lane((tid % 32) // 4 + 8 * half)
                    assert_equal(row_sum_row(m_iter, 2, wg, src), product_row)
                    # `shuffle_xor(1)` adds the other half of the same row.
                    assert_equal(row_sum_row(m_iter, 2, wg, src ^ 1), product_row)
    for n in seen:
        assert_equal(n, 1)


def test_assert_rows_close_rejects_nan_and_wrong_values() raises:
    """NaN must fail: a `diff > max` style check silently accepts it."""
    var expected: List[Float32] = [1, 1]
    assert_rows_close("ok", [Float32(1), Float32(1.001)], expected, 2, [0], 1e-2)
    with assert_raises():
        assert_rows_close("nan", [Float32(1), Float32(0) / Float32(0)], expected, 2, [0], 1e-2)
    with assert_raises():
        assert_rows_close("off", [Float32(1), Float32(2)], expected, 2, [0], 1e-2)


def test_sample_rows_includes_last_row() raises:
    var rows = sample_rows(1000, 8)
    assert_equal(len(rows), 8)
    assert_equal(rows[7], 999)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
