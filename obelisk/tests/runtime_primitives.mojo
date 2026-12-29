"""Tests of the parts of `runtime` that run on any host.

Each says which mistake it catches. `test_engine.py` runs this file.
"""

from std.memory import bitcast
from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from runtime.nvidia import (
    SUM_COLUMNS,
    FewRowSums,
    dim_trigger_count,
    LHS_COLUMNS,
    lhs_column,
    lhs_vecs_per_thread,
    load_lhs_factor,
    half_row_offset,
    row_sum_lane,
    summed_row,
    cells_per_load,
    lhs_step_offset,
    LOAD_COLUMNS,
    product_coord,
    rhs_step_offset,
    shared_row_offset,
    threads_per_row,
    grouped_task_coord,
    wgmma_fragment_coord,
)
from runtime.testing import (
    assert_rows_close,
    reference_matmul_row,
    reference_mxfp4_row,
    sample_rows,
)


# =======================================================================
# nvidia: which Task and which thread computes what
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
# nvidia: tensor memory
# =======================================================================


def check_product_is_read_once[BM: Int]() raises:
    """Every element of a product must belong to one thread, and the sums that a thread gets must
    be of the rows it reads."""
    comptime BN = 64
    var seen = List[Int](length=BM * BN, fill=0)
    for tid in range(128):
        comptime for first_column in range(0, BN, LOAD_COLUMNS):
            comptime for cell in range(cells_per_load[BM]):
                var at = product_coord[BM, cell](first_column, tid)
                seen[at[0] * BN + at[1]] += 1
                # `row_sum_of_cells` takes the sum of this thread, or for 64 rows of this lane.
                var src = tid
                comptime if BM == 64:
                    src = tid - tid % 32 + row_sum_lane((tid % 32) // 4 + 8 * ((cell >> 1) & 1))
                assert_equal(src // threads_per_row[BM], at[0])
    for n in seen:
        assert_equal(n, 1)


def test_products_are_read_from_tensor_memory_once() raises:
    """A slip would leave out elements of the result or scale a row by the norm of another one."""
    check_product_is_read_once[64]()
    check_product_is_read_once[128]()


def check_shares_cover_the_page[BM: Int, BK: Int]() raises:
    comptime PANEL = 64  # bf16 elements in 128 bytes
    comptime VEC = 8
    var seen = List[Int](length=BM * BK, fill=0)
    for tid in range(128):
        comptime for vec in range(BK // (threads_per_row[BM] * VEC)):
            var at = shared_row_offset[BM, PANEL, vec](tid)
            assert_equal((at // PANEL) % BM, tid // threads_per_row[BM])
            for e in range(VEC):
                seen[at + e] += 1
    for n in seen:
        assert_equal(n, 1)


def test_shares_of_row_sums_cover_the_page() raises:
    """An element that is summed twice, not at all or for another row changes a norm."""
    check_shares_cover_the_page[64, 128]()
    check_shares_cover_the_page[128, 64]()


def check_mxfp4_products[rows: Int, cols: Int, own_columns: Int]() raises:
    comptime STEPS = 128
    comptime Sums = FewRowSums[rows, cols, STEPS, 1, steps_at_once=8, own_columns=own_columns]
    var lhs = [Float32(i * 7 % 19 - 9) for i in range(rows * STEPS)]
    var page = List[UInt32](length=17 * cols, fill=0)
    for i in range(len(page)):
        # Any codes, and scales between 2^-1 and 2^2.
        var bits = UInt32(i + 1) * 2654435761
        bits ^= bits >> 15
        page[i] = bits if i < 16 * cols else (bits & 0x03030303) + 0x7E7E7E7E
    var result = List[Float32](length=rows * cols, fill=0)
    for tid in range(128):
        var sums = Sums(tid)
        sums.add_mxfp4_page[i=0](lhs.unsafe_ptr(), page.unsafe_ptr())
        if sums.share < Sums.num_shares:
            for row in range(rows):
                for c in range(min(own_columns, cols - sums.vec * own_columns)):
                    result[row * cols + sums.vec * own_columns + c] += sums.sums[0][row][c]
    var words = [bitcast[.float32](word) for word in page]
    for row in range(rows):
        var expected = reference_mxfp4_row(lhs, words, STEPS, cols, row)
        for c in range(cols):
            # The scales and the left operand are such that no sum is rounded.
            assert_equal(result[row * cols + c], expected[c])


def test_mxfp4_products() raises:
    """A wrong bit, scale or share changes a sum. A thread has a word of codes, less than all that
    share a scale, or several such blocks."""
    check_mxfp4_products[1, 16, 2]()
    check_mxfp4_products[3, 176, 3]()
    check_mxfp4_products[1, 256, 4]()


def test_threads_share_the_left_operand() raises:
    """A column that two threads have would be multiplied by its factor twice, and one that no
    thread has not at all. The last tile is wider than what is left of a row."""
    comptime STEPS = 128
    comptime NUM_STEPS = 23
    comptime COLS = 2880
    var factors = [Float32(col + 1) for col in range(COLS)]
    var seen = List[Float32](length=STEPS * NUM_STEPS, fill=0)
    for tid in range(128):
        var own = load_lhs_factor[STEPS, NUM_STEPS](factors.unsafe_ptr(), COLS, tid)
        for v in range(lhs_vecs_per_thread[STEPS, NUM_STEPS]()):
            var first = lhs_column(v, tid)
            if first < STEPS * NUM_STEPS:
                for c in range(LHS_COLUMNS):
                    seen[first + c] += own[v][c]
    for col in range(STEPS * NUM_STEPS):
        assert_equal(seen[col], Float32(col + 1) if col < COLS else 0)


def test_steps_of_a_product_start_at_their_columns() raises:
    """Each `tcgen05.mma` takes 16 columns of A and the same 16 rows of B. A wrong start pairs
    columns with rows that do not belong together. With 128 of them, A has a second panel."""
    comptime BM = 64
    comptime PANEL = 64  # bf16 elements in 128 bytes
    for step in range(128 // 16):
        var k = 16 * step
        assert_equal(lhs_step_offset[BM](step), 2 * ((k // PANEL) * BM * PANEL + k % PANEL))
        assert_equal(rhs_step_offset(step), 2 * k * PANEL)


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
