"""Matrix products with few rows, in plain arithmetic.

Tensor cores compute at least 64 rows, so for a product with one row they would mostly multiply
zeros, and a Task could not have fewer than 64 columns. Here a warpgroup multiplies by itself. The
left operand stays in SMEM for the whole Task, and the weights go by in pages.

The columns of a page are divided among the lanes in vectors of 4, and its steps among threads
with the same columns, which each hold a *share* of the sums:

```text
page[k, n]    n = 0..4   4..8   8..12  12..16
k = 0           t0       t1      t2      t3       share 0
k = 1           t4       t5      t6      t7       share 1
...
k = num_shares  t0       t1      t2      t3       share 0
```
"""

from std.bit import prev_power_of_two
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp

from .aligned import load_aligned, store_aligned

comptime _THREADS = 4 * WARP_SIZE
"""The threads of a warpgroup."""

comptime SUM_COLUMNS = 4
"""Columns of the vectors in which sums are kept, stored and read."""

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


struct FewRowSums[rows: Int, cols: Int, steps: Int, num_products: Int](TrivialRegisterPassable):
    """One thread's share of the sums of a Task, `num_products` products with `[rows, cols]`
    elements, whose pages have `steps` steps."""

    comptime Vec = SIMD[.float32, SUM_COLUMNS]
    comptime num_shares = few_row_shares[Self.cols]()
    comptime vecs_per_row = Self.cols // SUM_COLUMNS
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
        comptime batch = min(own_steps, max(1, prev_power_of_two(32 // Self.rows)), 8)
        if self.share >= Self.num_shares:
            return
        comptime for first in range(0, own_steps, batch):
            var weights = StaticTuple[SIMD[dtype, SUM_COLUMNS], batch](fill = 0)
            var elems = StaticTuple[StaticTuple[Scalar[dtype], Self.rows], batch](fill = {fill = 0})
            comptime for b in range(batch):
                var k = self.share + (first + b) * Self.num_shares
                weights[b] = load_aligned[SUM_COLUMNS](rhs, k * Self.cols + self.vec * SUM_COLUMNS)
                comptime for row in range(Self.rows):
                    elems[b][row] = lhs[unsafe_offset=row * Self.steps + k]
            comptime for b in range(batch):
                var weight = weights[b].cast[.float32]()
                comptime for row in range(Self.rows):
                    self.sums[i][row] = weight.fma(
                        Self.Vec(elems[b][row].cast[.float32]()), self.sums[i][row]
                    )

    @inline(.always)
    def store(self, dst: MutPointer[Float32, _, address_space=AddressSpace.shared]):
        """Writes this thread's share to SMEM, where `total` finds it."""
        if self.share >= Self.num_shares:
            return
        comptime for i in range(Self.num_products):
            comptime for row in range(Self.rows):
                var at = (i * Self.num_shares + self.share) * Self.rows + row
                store_aligned[SUM_COLUMNS](
                    dst, at * Self.cols + self.vec * SUM_COLUMNS, self.sums[i][row]
                )

    @staticmethod
    @inline(.always)
    def total[
        i: Int
    ](
        src: MutPointer[Float32, _, address_space=AddressSpace.shared], row: Int, vec: Int
    ) -> Self.Vec:
        """Returns the sum over all shares of 4 columns of product `i`, once all are stored."""
        var total = Self.Vec(0.0)
        comptime for share in range(Self.num_shares):
            var at = (i * Self.num_shares + share) * Self.rows + row
            total += load_aligned[SUM_COLUMNS](src, at * Self.cols + vec * SUM_COLUMNS)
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
    comptime VEC = 8
    comptime num_vecs = num_steps * steps // VEC
    var part = Float32(0.0)
    comptime for first in range(0, num_vecs, _THREADS):
        var vec = first + tid_in_wg
        if vec < num_vecs:
            var elems = load_aligned[VEC](lhs, lhs_offset[rows, steps](row, vec * VEC))
            part += f[VEC](elems.cast[.float32]()).reduce_add()
    return warp.sum(part)
