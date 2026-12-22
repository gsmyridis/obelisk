"""Unit tests for Obelisk's Hopper (`sm_90a`) Mojo runtime primitives."""

from std.testing import assert_equal, assert_true, TestSuite
from obelisk_sm90 import swizzle_grid_2d, dim_trigger_with_tail, count_substring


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
