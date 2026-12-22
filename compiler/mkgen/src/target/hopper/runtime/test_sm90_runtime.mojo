"""Unit tests for Obelisk's Hopper (`sm_90a`) Mojo runtime primitives."""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from obelisk_sm90 import (
    assert_rows_close,
    count_substring,
    dim_trigger_with_tail,
    reference_matmul_rows,
    sample_rows,
    swizzle_grid_2d,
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


def test_reference_matmul_rows_non_square_with_relu() raises:
    """A 2x3 @ 3x2 product with a negative entry catches swapped K/N strides and a lost ReLU."""
    var a: List[Float32] = [1, 2, 3, -1, 0, 1]
    var b: List[Float32] = [1, 2, 3, 4, 5, -6]
    var c = reference_matmul_rows[DType.float16, True](a, b, 3, 2, [0, 1], 2)
    assert_equal(c, [Float32(22), Float32(0), Float32(4), Float32(0)])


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
