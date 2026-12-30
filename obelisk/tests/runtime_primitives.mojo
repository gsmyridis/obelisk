"""Tests of the parts of `runtime` that run on any host.

Each says which mistake it catches. `test_engine.py` runs this file.
"""

from max.gpu.memory import AddressSpace
from std.memory import bitcast
from std.math import ceildiv
from std.utils.static_tuple import StaticTuple
from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from runtime.nvidia import (
    CACHE_ROWS,
    SUM_COLUMNS,
    CacheProducts,
    FewRowSums,
    Mxfp4Products,
    PageCursor,
    RowGroups,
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
    split_weights,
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


def mxfp4_words(count: Int, cols: Int) -> List[UInt32]:
    """Groups of any codes, and scales between 2^-1 and 2^2."""
    var words = List[UInt32](length=count, fill=0)
    for i in range(count):
        var bits = UInt32(i + 1) * 2654435761
        bits ^= bits >> 15
        words[i] = bits if i // cols % 17 < 16 else (bits & 0x03030303) + 0x7E7E7E7E
    return words^


def check_mxfp4_products[rows: Int, cols: Int, own_columns: Int]() raises:
    comptime STEPS = 128
    comptime Sums = FewRowSums[rows, cols, STEPS, 1, steps_at_once=8, own_columns=own_columns]
    var lhs = [Float32(i * 7 % 19 - 9) for i in range(rows * STEPS)]
    var page = mxfp4_words(17 * cols, cols)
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


def multiply_as_tensor_cores[
    columns: Int
](
    weights: List[SIMD[.uint32, 4]],
    lhs: List[BFloat16],
    core: Int,
    mut result: List[List[Float32]],
    first_cell: Int,
):
    """What `wgmma.mma_async.sync.aligned.m64n<columns>k16.f32.bf16.bf16` computes from the fragments
    of 128 threads and the core matrices from `core` on, as the PTX ISA lays them out."""
    for tid in range(128):
        comptime for cell in range(columns // 2):
            var at = wgmma_fragment_coord[cell](0, 1, 0, tid)
            var sum = Float32(0)
            for k in range(16):
                # Lane `4 g + p` has steps `2 p + {0, 1}` of both halves, for rows `g` and `g + 8`.
                var in_warp = at[0] % 16
                var holder = at[0] // 16 * 32 + in_warp % 8 * 4 + k % 8 // 2
                var register = weights[holder][k // 8 * 2 + in_warp // 8]
                var weight = bitcast[.bfloat16, 2](register)[k % 2].cast[.float32]()
                # A core matrix has 8 columns of 8 steps. Those for the next columns come first.
                var cores = core + k // 8 * (columns // 8) + at[1] // 8
                sum += weight * lhs[cores * 64 + at[1] % 8 * 8 + k % 8].cast[.float32]()
            result[tid][first_cell + cell] += sum


def check_mxfp4_tensor_cores[rows: Int, cols: Int]() raises:
    comptime STEPS = 128
    comptime PAGES = 2
    comptime Products = Mxfp4Products[rows, cols, 1]
    comptime CELLS = Products.mma_columns // 2
    var lhs = [Float32(i * 7 % 19 - 9) for i in range(rows * STEPS * PAGES)]
    # What no Task writes must not matter.
    var stored = List[BFloat16](length=PAGES * Products.page_lhs_elems, fill=BFloat16(1000))
    for row in range(rows):
        for col in range(0, STEPS * PAGES, LHS_COLUMNS):
            var elems = SIMD[.float32, LHS_COLUMNS](0)
            for c in range(LHS_COLUMNS):
                elems[c] = lhs[row * STEPS * PAGES + col + c]
            Products.store_lhs(stored.unsafe_ptr(), row, col, elems)
    var pages = mxfp4_words(PAGES * 17 * cols, cols)

    var cells = [List[Float32](length=Products.num_mmas * CELLS, fill=0) for _ in range(128)]
    for page in range(PAGES):
        var rhs = pages.unsafe_ptr().unsafe_offset(page * 17 * cols)
        comptime for mma in range(Products.num_mmas):
            comptime for block in range(Products.own_blocks):
                comptime for half in range(2):
                    var weights = [
                        Products.fragment[block, half](
                            Products(tid).load_codes[block](rhs)[mma],
                            Products(tid).load_scales(rhs)[mma],
                        )
                        for tid in range(128)
                    ]
                    var first_step = page * Products.own_steps + block * 32 + half * 16
                    multiply_as_tensor_cores[Products.mma_columns](
                        weights,
                        stored,
                        first_step // 8 * (Products.mma_columns // 8),
                        cells,
                        mma * CELLS,
                    )

    var shares = List[Float32](length=Products.num_shares * rows * cols, fill=0)
    for tid in range(128):
        var products = Products(tid)
        comptime for mma in range(Products.num_mmas):
            comptime for cell in range(CELLS):
                products.sums[0][mma][cell] = cells[tid][mma * CELLS + cell]
        products.store(shares.unsafe_ptr())
    var words = [bitcast[.float32](word) for word in pages]
    for row in range(rows):
        var expected = reference_mxfp4_row(lhs, words, STEPS * PAGES, cols, row)
        for vec in range(cols // SUM_COLUMNS):
            var total = Products.total[0](shares.unsafe_ptr(), row, vec)
            comptime for c in range(SUM_COLUMNS):
                assert_equal(total[c], expected[vec * SUM_COLUMNS + c])


def test_mxfp4_products_of_tensor_cores() raises:
    """A step, column or share at another place than the instruction expects gives other sums. A tile
    fills instructions by itself or with several shares, and its rows one core matrix or two."""
    check_mxfp4_tensor_cores[1, 192]()
    check_mxfp4_tensor_cores[1, 96]()
    check_mxfp4_tensor_cores[3, 48]()


def multiply_cache_page[
    columns: Int
](lhs: List[Float32], rhs: List[BFloat16], tid: Int) -> List[Float32]:
    """The registers of thread `tid` of a warpgroup after `lhs @ rhs`, where `lhs` is
    `[64 rows, 64 steps]` in the order of its rows, and `rhs` lies in core matrices as the PTX ISA lays
    them out."""
    var registers = List[Float32]()
    comptime for frag in range(columns // 2):
        var at = wgmma_fragment_coord[frag](0, 1, 0, tid)
        var sum = Float32(0)
        for k in range(CACHE_ROWS):
            # A core matrix has 8 columns of 8 steps. Those for the next columns come first.
            var core = k // 8 * (columns // 8) + at[1] // 8
            var elem = rhs[core * 64 + at[1] % 8 * 8 + k % 8].cast[.float32]()
            sum += lhs[at[0] * CACHE_ROWS + k] * elem
        registers.append(sum)
    return registers^


def check_cache_products[num_heads: Int]() raises:
    comptime Products = CacheProducts[num_heads]
    comptime N = CACHE_ROWS
    comptime LANE_DIMS = 2
    # Small integers, so that all sums are exact.
    var keys = [Float32(i * 7 % 19 - 9) for i in range(N * N)]
    var queries = [Float32(i * 5 % 17 - 8) for i in range(num_heads * N)]
    var stored = List[BFloat16](length=Products.query_elems, fill=BFloat16(1000))
    for head in range(num_heads):
        for dim in range(0, N, LANE_DIMS):
            var elems = SIMD[.float32, LANE_DIMS](0)
            for i in range(LANE_DIMS):
                elems[i] = queries[head * N + dim + i]
            Products.store_query(stored.unsafe_ptr(), head, dim, elems)
    var seen = List[Int](length=N * num_heads, fill=0)
    for tid in range(128):
        var product = multiply_cache_page[num_heads](keys, stored, tid)
        var registers = StaticTuple[Float32, num_heads // 2](fill=0.0)
        for i in range(len(product)):
            registers[i] = product[i]
        var scores = Products._rows(registers)
        comptime for half in range(2):
            comptime for i in range(Products.own_heads):
                var token = Products.row[half](tid)
                var head = Products.head[i](tid)
                seen[token * num_heads + head] += 1
                var expected = Float32(0)
                for k in range(N):
                    expected += keys[token * N + k] * queries[head * N + k]
                assert_equal(scores[half][i], expected)
    for n in seen:
        assert_equal(n, 1)

    # Weights with 24 significant bits each. The three parts of them must meet the same values.
    var weights = [Float32(i * 1031 % 8191 + 1) / 8192 for i in range(N * num_heads)]
    var parts = List[BFloat16](length=Products.weight_elems, fill=BFloat16(1000))
    for tid in range(128):
        var own = Products.Rows(fill=0.0)
        comptime for half in range(2):
            comptime for i in range(Products.own_heads):
                own[half][i] = weights[Products.row[half](tid) * num_heads + Products.head[i](tid)]
        Products.store_weights(parts.unsafe_ptr(), tid, own)
    # The rows of the second product are the dimensions, and its steps the tokens.
    var values_by_dim = [keys[i % N * N + i // N] for i in range(N * N)]
    for tid in range(128):
        var product = multiply_cache_page[3 * num_heads](values_by_dim, parts, tid)
        var registers = StaticTuple[Float32, 3 * num_heads // 2](fill=0.0)
        for i in range(len(product)):
            registers[i] = product[i]
        var sums = Products._rows(registers)
        comptime for half in range(2):
            comptime for i in range(Products.own_heads):
                var expected = Float32(0)
                for token in range(N):
                    expected += (
                        weights[token * num_heads + Products.head[i](tid)]
                        * keys[token * N + Products.row[half](tid)]
                    )
                assert_equal(sums[half][i], expected)


def test_products_of_attention() raises:
    """A query, a weight or a part of one at another place than the instruction expects, or a register
    taken for another head, gives other sums. With 16 heads a thread has more than one chunk."""
    check_cache_products[8]()
    check_cache_products[16]()


def test_parts_of_a_weight_add_up_to_it() raises:
    """A rounded weight would change the result of attention by more than the order of its sums."""
    for bits in [0x3F800000, 0x3F7FFFFF, 0x3EAAAAAB, 0x33800001, 0x3F00FF01, 0]:
        var weight = bitcast[.float32](UInt32(bits))
        var parts = split_weights(weight)
        var sum = Float32(0)
        comptime for i in range(3):
            sum += parts[2 - i].cast[.float32]()
        assert_equal(sum, weight)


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


def test_every_row_is_in_one_group_with_its_matrix() raises:
    """A row that no group has is never computed, and its Event never signals. A row in the wrong group
    is multiplied by the weights of another expert. Every matrix has more rows than fit in a group, and
    groups have rows in both of the masks that say where groups start."""
    comptime MAX_ROWS = 3
    comptime NUM_MATRICES = 5
    comptime NUM_ROWS = 45
    comptime Groups = RowGroups[NUM_ROWS, MAX_ROWS, AddressSpace.generic]
    var words = List[Int32](length=Groups.num_words, fill=99)
    var groups = Groups(words.unsafe_ptr())
    # What `build` does, whose barriers only a GPU has.
    for row in range(NUM_ROWS):
        # The squares leave uneven numbers of rows for the matrices.
        groups.set_matrix(row, row * row % NUM_MATRICES if row % 7 else 2)
    var counts = List[Int](length=NUM_MATRICES, fill=0)
    for row in range(NUM_ROWS):
        counts[groups.matrix(row)] += 1
    for mask in range(Groups.num_masks):
        var first_rows: UInt32 = 0
        for row in range(mask * 32, min(mask * 32 + 32, NUM_ROWS)):
            if groups.find_group(row)[1] == 0:
                first_rows |= UInt32(1) << UInt32(row % 32)
        groups.set_first_rows(mask, first_rows)
    for member in range(NUM_ROWS * MAX_ROWS):
        groups.clear(member)
    for row in range(NUM_ROWS):
        var first, position = groups.find_group(row)
        groups.place(row, first, position)
    var num_groups = 0
    for count in counts:
        num_groups += ceildiv(count, MAX_ROWS)
    assert_equal(groups.num_groups(), num_groups)
    var seen = List[Int](length=NUM_ROWS, fill=0)
    for group in range(groups.num_groups()):
        assert_true(groups.num_members(group) > 0)
        for member in range(groups.num_members(group)):
            var row = groups.row(group, member)
            seen[row] += 1
            assert_equal(groups.matrix(row), groups.matrix(groups.row(group, 0)))
    for count in seen:
        assert_equal(count, 1)
    _ = words^


def test_warpgroups_take_every_page_once() raises:
    """A page that nobody takes leaves its products out of the sums, and one that both take is counted
    twice. An odd number of pages makes the warpgroups swap turns."""
    comptime NUM_STEPS = 5
    comptime NUM_TILES = 4
    var seen = List[Int](length=NUM_TILES * NUM_STEPS, fill=0)
    for warpgroup in range(2):
        var page = PageCursor[NUM_STEPS, 2](0, warpgroup)
        var count = 0
        while page.tile < NUM_TILES:
            seen[page.tile * NUM_STEPS + page.step] += 1
            count += 1
            page.advance()
        assert_equal(count, NUM_TILES * NUM_STEPS // 2)
    for count in seen:
        assert_equal(count, 1)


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
