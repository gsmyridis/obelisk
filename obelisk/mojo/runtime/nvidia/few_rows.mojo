"""Matrix products with few rows, in plain arithmetic.

Tensor cores compute at least 64 rows, so for a product with one row they would mostly multiply
zeros, and a Task could not have fewer than 64 columns. Here a warpgroup multiplies by itself. The
left operand stays in SMEM for the whole Task, and the weights go by in pages.

The columns of a page are divided among the lanes in vectors of 4, and its steps among threads
with the same columns, which each hold a *share* of the sums:

```text
page[k, n]     n = 0..4   4..8   8..12  12..16
k = 0..4         t0       t1      t2      t3       share 0
k = 4..8         t4       t5      t6      t7       share 1
...
```

The steps of a share are consecutive, so that a thread reads several elements of a row of the left
operand at once. Read one by one, they would take a load per row for every load of weights.
"""

from std.bit import prev_power_of_two
from std.math import ceildiv
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp

from ..scalar import widen
from .aligned import load_aligned, store_aligned
from .mxfp4 import (
    BLOCK_WORDS,
    GROUP_STEPS,
    SCALE_WORD,
    WORD_STEPS,
    block_factors,
    decode_codes,
    scaled_lhs,
)

comptime _THREADS = 4 * WARP_SIZE
"""The threads of a warpgroup."""

comptime SUM_COLUMNS = 4
"""Columns of the vectors in which sums are kept, stored and read."""

comptime LHS_COLUMNS = 8
"""Columns of the vectors in which the threads divide a whole row of the left operand."""

comptime _LHS_VEC = 4
"""Elements of a row of the left operand that are read at once."""

comptime _ElementwiseFn = def[W: Int](SIMD[DType.float32, W]) thin -> SIMD[DType.float32, W]


@inline(.always)
def few_row_shares[cols: Int]() -> Int:
    """Returns how many threads divide the steps of a page with `cols` columns. It is a power of
    two, so that it divides the steps of a page. Some threads may have nothing to do."""
    return prev_power_of_two(_THREADS // (cols // SUM_COLUMNS))


@inline(.always)
def lhs_offset[rows: Int, steps: Int](row: Int, k: Int) -> Int:
    """Returns where element `[row, k]` of the left operand is, which was loaded in tiles of
    `[rows, steps]`."""
    return (Int(UInt(k) // UInt(steps)) * rows + row) * steps + Int(UInt(k) % UInt(steps))


@inline(.always)
def lhs_vecs_per_thread[steps: Int, num_steps: Int, num_threads: Int = _THREADS]() -> Int:
    """Returns how many vectors of a row of the left operand a thread has at most."""
    return ceildiv(num_steps * steps // LHS_COLUMNS, num_threads)


@inline(.always)
def lhs_column[num_threads: Int = _THREADS](v: Int, tid: Int) -> Int:
    """Returns the first column of vector `v` of thread `tid` of `num_threads`. It may be past the last
    one."""
    return (v * num_threads + tid) * LHS_COLUMNS


@inline(.always)
def load_lhs_factor[
    dtype: DType, //, steps: Int, num_steps: Int, num_threads: Int = _THREADS
](factor: MutPointer[Scalar[dtype], _, address_space=_], cols: Int, tid: Int) -> StaticTuple[
    SIMD[.float32, LHS_COLUMNS], lhs_vecs_per_thread[steps, num_steps, num_threads]()
]:
    """Loads one value for each column of the left operand that this thread has, of which there are
    `cols`. The rest are zero."""
    comptime num_vecs = lhs_vecs_per_thread[steps, num_steps, num_threads]()
    var loaded = StaticTuple[SIMD[dtype, LHS_COLUMNS], num_vecs](fill=0)
    comptime for v in range(num_vecs):
        var col = lhs_column[num_threads](v, tid)
        if col < cols:
            loaded[v] = load_aligned[LHS_COLUMNS](factor, col)
    var values = StaticTuple[SIMD[.float32, LHS_COLUMNS], num_vecs](fill=0)
    comptime for v in range(num_vecs):
        values[v] = widen(loaded[v])
    return values


struct FewRowSums[
    rows: Int,
    cols: Int,
    steps: Int,
    num_products: Int,
    steps_at_once: Int = _LHS_VEC,
    own_columns: Int = SUM_COLUMNS,
](TrivialRegisterPassable):
    """One thread's share of the sums of a Task, `num_products` products with `[rows, cols]`
    elements, whose pages have `steps` steps.

    A share has at least `steps_at_once` of them. A thread computes `own_columns` columns, at most
    `SUM_COLUMNS`. The other lanes of its vectors are never read, so they cost nothing."""

    comptime Vec = SIMD[.float32, SUM_COLUMNS]
    comptime num_shares = min(few_row_shares[Self.cols](), Self.steps // Self.steps_at_once)
    comptime vecs_per_row = ceildiv(Self.cols, Self.own_columns)
    comptime stored_floats = Self.num_products * Self.num_shares * Self.rows * Self.cols
    """The size of the shares of all threads."""

    var vec: Int
    """Which vector of columns this thread has."""
    var share: Int
    var sums: StaticTuple[StaticTuple[Self.Vec, Self.rows], Self.num_products]

    @inline(.always)
    def __init__(out self, tid_in_wg: Int):
        """The sums before the first page."""
        self.vec = Int(UInt(tid_in_wg) % UInt(Self.vecs_per_row))
        self.share = Int(UInt(tid_in_wg) // UInt(Self.vecs_per_row))
        self.sums = {fill = {fill = Self.Vec(0.0)}}

    @inline(.always)
    def add_page[
        dtype: DType, i: Int
    ](
        mut self,
        lhs: MutPointer[Scalar[dtype], _, address_space=AddressSpace.shared],
        rhs: MutPointer[Scalar[dtype], _, address_space=AddressSpace.shared],
    ):
        """Adds the steps of one page to product `i`.

        Args:
            lhs: The tile `[rows, steps]` of the left operand for these steps.
            rhs: The page `[steps, cols]`.
        """
        comptime own_steps = Self.steps // Self.num_shares
        # Loads that are issued together hide the latency of SMEM. More of them take more registers.
        comptime batch = min(own_steps, max(_LHS_VEC, prev_power_of_two(32 // Self.rows)), 8)
        comptime assert batch % _LHS_VEC == 0, "a share has too few steps"
        if self.share >= Self.num_shares:
            return
        comptime for first in range(0, own_steps, batch):
            var weights = StaticTuple[SIMD[dtype, SUM_COLUMNS], batch](fill=0)
            var elems = StaticTuple[
                StaticTuple[SIMD[dtype, _LHS_VEC], Self.rows], batch // _LHS_VEC
            ](fill={fill = 0})
            comptime for b in range(batch):
                var k = self.share * own_steps + first + b
                weights[b] = load_aligned[SUM_COLUMNS](rhs, k * Self.cols + self.vec * SUM_COLUMNS)
                comptime if b % _LHS_VEC == 0:
                    comptime for row in range(Self.rows):
                        elems[b // _LHS_VEC][row] = load_aligned[_LHS_VEC](
                            lhs, row * Self.steps + k
                        )
            var lhs_wide = StaticTuple[
                StaticTuple[SIMD[.float32, _LHS_VEC], Self.rows], batch // _LHS_VEC
            ](fill={fill = 0})
            comptime for v in range(batch // _LHS_VEC):
                comptime for row in range(Self.rows):
                    lhs_wide[v][row] = widen(elems[v][row])
            comptime for b in range(batch):
                var weight = widen(weights[b])
                comptime for row in range(Self.rows):
                    self.sums[i][row] = weight.fma(
                        Self.Vec(lhs_wide[b // _LHS_VEC][row][b % _LHS_VEC]),
                        self.sums[i][row],
                    )

    @inline(.always)
    def add_mxfp4_page[
        dtype: DType, i: Int
    ](
        mut self,
        lhs: MutPointer[Scalar[dtype], _, address_space=_],
        rhs: MutPointer[UInt32, _, address_space=_],
    ):
        """As `add_page`, for a page with 4-bit weights and their scales."""
        comptime assert Self.steps == GROUP_STEPS, "a page must be one group"
        comptime own_words = GROUP_STEPS // Self.num_shares // WORD_STEPS
        comptime block_words = min(own_words, BLOCK_WORDS)
        # Loads that are issued together, as in `add_page`. Each takes 4 registers, and 4 for
        # every row of the left operand.
        comptime batch = min(block_words, max(1, prev_power_of_two(max(1, 4 // Self.rows))))
        if self.share >= Self.num_shares:
            return
        var first_word = self.share * own_words
        var scales = self._own_words(rhs, SCALE_WORD)
        comptime for block in range(0, own_words, block_words):
            var block_sums = StaticTuple[Self.Vec, Self.rows](fill=Self.Vec(0.0))
            comptime for first in range(block, block + block_words, batch):
                var codes = StaticTuple[SIMD[.uint32, SUM_COLUMNS], batch](fill=0)
                var elems = StaticTuple[StaticTuple[SIMD[dtype, WORD_STEPS], Self.rows], batch](
                    fill={fill = 0}
                )
                comptime for b in range(batch):
                    var word = first_word + first + b
                    codes[b] = self._own_words(rhs, word)
                    comptime for row in range(Self.rows):
                        elems[b][row] = load_aligned[WORD_STEPS](
                            lhs, row * Self.steps + word * WORD_STEPS
                        )
                comptime for b in range(batch):
                    var lhs_wide = StaticTuple[SIMD[.float32, WORD_STEPS], Self.rows](fill=0)
                    comptime for row in range(Self.rows):
                        lhs_wide[row] = scaled_lhs(widen(elems[b][row]))
                    comptime for step in range(WORD_STEPS):
                        var weight = decode_codes[step](codes[b])
                        comptime for row in range(Self.rows):
                            block_sums[row] = weight.fma(
                                Self.Vec(lhs_wide[row][step]), block_sums[row]
                            )
            var factors = block_factors(scales, Int(UInt(first_word + block) // UInt(BLOCK_WORDS)))
            comptime for row in range(Self.rows):
                self.sums[i][row] = block_sums[row].fma(factors, self.sums[i][row])

    @inline(.always)
    def _own_words(
        self, page: MutPointer[UInt32, _, address_space=_], row: Int
    ) -> SIMD[.uint32, SUM_COLUMNS]:
        """Loads the words of row `row` for the columns of this thread."""
        var at = row * Self.cols + self.vec * Self.own_columns
        comptime if Self.own_columns == SUM_COLUMNS:
            return load_aligned[SUM_COLUMNS](page, at)
        var words = SIMD[.uint32, SUM_COLUMNS](0)
        comptime for column in range(Self.own_columns):
            words[column] = load_aligned[1](page, at + column)
        return words

    @inline(.always)
    def store(self, dst: MutPointer[Float32, _, address_space=AddressSpace.shared]):
        """Writes this thread's share to SMEM, where `total` finds it."""
        if self.share >= Self.num_shares:
            return
        comptime for i in range(Self.num_products):
            comptime for row in range(Self.rows):
                var at = (i * Self.num_shares + self.share) * Self.rows + row
                comptime if Self.own_columns == SUM_COLUMNS:
                    store_aligned[SUM_COLUMNS](
                        dst, at * Self.cols + self.vec * SUM_COLUMNS, self.sums[i][row]
                    )
                else:
                    comptime for c in range(Self.own_columns):
                        var col = self.vec * Self.own_columns + c
                        if col < Self.cols:
                            dst[unsafe_offset=at * Self.cols + col] = self.sums[i][row][c]

    @staticmethod
    @inline(.always)
    def total[
        i: Int
    ](
        src: MutPointer[Float32, _, address_space=AddressSpace.shared], row: Int, vec: Int
    ) -> Self.Vec:
        """Returns the sum over all shares of 4 columns of product `i`, once all are stored."""
        return total_of_shares[Self.rows, Self.cols, Self.num_shares, i](src, row, vec)


@inline(.always)
def total_of_shares[
    rows: Int, cols: Int, num_shares: Int, i: Int
](src: MutPointer[Float32, _, address_space=_], row: Int, vec: Int) -> SIMD[.float32, SUM_COLUMNS]:
    """Returns vector `vec` of row `row` of product `i`, the sum of what the shares have there. Each
    share of each product is stored as `[rows, cols]`."""
    var total = SIMD[.float32, SUM_COLUMNS](0.0)
    comptime for share in range(num_shares):
        var at = (i * num_shares + share) * rows + row
        total += load_aligned[SUM_COLUMNS](src, at * cols + vec * SUM_COLUMNS)
    return total


@inline(.always)
def few_row_sum[
    dtype: DType,
    //,
    f: _ElementwiseFn,
    rows: Int,
    steps: Int,
    num_steps: Int,
](
    lhs: MutPointer[Scalar[dtype], _, address_space=AddressSpace.shared],
    row: Int,
    tid_in_wg: Int,
) -> Float32:
    """Returns this warp's part of the sum of `f` over row `row` of the left operand, which has
    `num_steps` tiles of `[rows, steps]`. The 4 parts together are the sum."""
    var part = Float32(0.0)
    comptime for v in range(lhs_vecs_per_thread[steps, num_steps]()):
        var col = lhs_column(v, tid_in_wg)
        if col < num_steps * steps:
            var elems = load_aligned[LHS_COLUMNS](lhs, lhs_offset[rows, steps](row, col))
            part += f[LHS_COLUMNS](widen(elems)).reduce_add()
    return warp.sum(part)
