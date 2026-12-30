"""Matrix products with few rows and 4-bit weights, on the tensor cores of Hopper.

Threads decode the weights into registers, from which `wgmma.mma_async` takes its left operand. So no
decoded weight goes back to SMEM. The instruction computes at least 64 rows and as few as 8 columns,
so the operands are swapped: the columns of a tile are the rows of the product, and its few rows are
the columns. `runtime.nvidia.tensor_memory` does the same on Blackwell, with weights of 16 bits.

An instruction takes 16 steps. Its operand has a thread hold two rows, for 4 of these steps:

```text
             k = 0..2  2..4  4..6  6..8  8..10 10..12 12..14 14..16
row g           p=0      1     2     3     0      1      2      3       p, g: lane 4 g + p of a warp
row g + 8       p=0      1     2     3     0      1      2      3
```

In the order in which the weights are stored, a thread would need 4 of the 8 codes in each word that it
loads. But a sum over `k` does not depend on the order of the steps, nor does it matter which column is
which row of the product. So both are assigned to suit the loads:

- The 32 steps of a scale are the 4 words `p`, and two instructions take them. Lane `4 g + p` decodes
  all 8 steps of word `p`. `store_lhs` puts the left operand in the same order, once per Task.
- The rows `g` and `g + 8` are neighbouring columns, so one load brings the words of both.

If the columns of a tile do not fill instructions with 64 rows, several *shares* of it do. Each share
has part of the steps, and its own columns of the left operand. A product also has elements in which
the weights of one share meet the left operand of another. These are not used.
"""

from std.math import gcd
from std.memory import bitcast
from std.sys import size_of
from std.sys._assembly import inlined_assembly
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.compute.mma import (
    WGMMADescriptor,
    wgmma_async,
    wgmma_commit_group_sync,
    wgmma_fence_aligned,
    wgmma_wait_group_sync,
)
from max.gpu.memory import AddressSpace

from .aligned import load_aligned, store_aligned
from .few_rows import LHS_COLUMNS, SUM_COLUMNS, total_of_shares
from .mxfp4 import (
    BLOCK_WORDS,
    GROUP_STEPS,
    SCALE_WORD,
    WORD_STEPS,
    decode_pair,
    pair_factors,
    scaled_lhs,
)
from .tiles import wgmma_fragment_coord

comptime _MMA_ROWS = 64
comptime _MMA_STEPS = 16
comptime _BLOCK_STEPS = BLOCK_WORDS * WORD_STEPS
"""Steps that share a scale."""

comptime _CORE_COLUMNS = 8
comptime _CORE_STEPS = 8
"""An operand in SMEM consists of core matrices: 8 columns with 16 bytes of consecutive steps each."""


struct Mxfp4Products[rows: Int, cols: Int, num_products: Int](TrivialRegisterPassable):
    """One thread's registers of `num_products` products with `[rows, cols]` elements, whose pages
    are a group of 4-bit weights each."""

    comptime num_shares = _MMA_ROWS // gcd(_MMA_ROWS, Self.cols)
    """The fewest shares whose columns fill whole instructions."""
    comptime own_steps = GROUP_STEPS // Self.num_shares
    """Steps of a page that a share has."""
    comptime own_blocks = Self.own_steps // _BLOCK_STEPS
    comptime mma_columns = 8 if Self.rows * Self.num_shares <= 8 else 16
    comptime num_mmas = Self.cols * Self.num_shares // _MMA_ROWS
    """Instructions that hold the columns of all shares, for the same steps."""
    comptime page_lhs_elems = Self.own_steps * Self.mma_columns
    """Elements that `store_lhs` writes for each page."""

    comptime Cells = SIMD[.float32, Self.mma_columns // 2]
    """This thread's elements of the result of one instruction."""
    comptime Words = StaticTuple[SIMD[.uint32, 2], Self.num_mmas]
    """For each instruction, a word for both of the columns that this thread has in it."""

    var tid_in_wg: Int
    var sums: StaticTuple[StaticTuple[Self.Cells, Self.num_mmas], Self.num_products]

    @inline(.always)
    def __init__(out self, tid_in_wg: Int):
        """The sums before the first page."""
        comptime assert Self.own_blocks > 0, "a share must have whole blocks"
        comptime assert Self.rows * Self.num_shares <= Self.mma_columns, "too many rows"
        self.tid_in_wg = tid_in_wg
        self.sums = {fill = {fill = Self.Cells(0.0)}}

    @staticmethod
    @inline(.always)
    def store_lhs(
        dst: MutPointer[BFloat16, _, address_space=_],
        row: Int,
        col: Int,
        elems: SIMD[.float32, LHS_COLUMNS],
    ):
        """Writes elements of row `row` of the left operand, from column `col` on, to where the
        products read them. Page `k` finds its part at `k * page_lhs_elems`.

        `col` is a multiple of `LHS_COLUMNS`, so the elements belong to the codes of one word.
        Whoever starts products must see these writes, also through the async proxy.
        """
        comptime assert LHS_COLUMNS == WORD_STEPS
        var page = Int(UInt(col) // UInt(GROUP_STEPS))
        var step = Int(UInt(col) % UInt(GROUP_STEPS))
        var share = Int(UInt(step) // UInt(Self.own_steps))
        var own_step = Int(UInt(step) % UInt(Self.own_steps))
        var block = page * Self.own_blocks + Int(UInt(own_step) // UInt(_BLOCK_STEPS))
        var word = Int(UInt(own_step) % UInt(_BLOCK_STEPS)) // WORD_STEPS
        var scaled = scaled_lhs(elems).cast[.bfloat16]()
        # What depends on the thread is added first. The rest is then a constant of each store and
        # not one more register, of which a loop over the rows would keep many.
        var first_core = block * (WORD_STEPS // 2) * Self.mma_columns
        var own = dst.unsafe_offset(
            (first_core + share * Self.rows) * _CORE_STEPS + 2 * word
        ).unsafe_offset(row * _CORE_STEPS)
        # Each pair of steps goes to another core matrix, two for each instruction.
        comptime for pair in range(WORD_STEPS // 2):
            store_aligned[2](
                own,
                pair * Self.mma_columns * _CORE_STEPS,
                scaled.slice[2, offset=2 * pair](),
            )

    @inline(.always)
    def add_page[
        i: Int
    ](
        mut self,
        lhs: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
        rhs: MutPointer[UInt32, _, address_space=AddressSpace.shared],
    ):
        """Adds the steps of one page to product `i`. All threads of the warpgroup call this.

        Args:
            lhs: What `store_lhs` wrote for these steps.
            rhs: The page, with a group of `cols` columns.
        """
        # In units of 16 bytes: from 8 columns to the next 8, and from 8 steps to the next 8.
        var lhs_desc = WGMMADescriptor[.bfloat16].create[_CORE_COLUMNS, Self.mma_columns](lhs)
        var scales = self.load_scales(rhs)
        comptime for block in range(Self.own_blocks):
            var codes = self.load_codes[block](rhs)
            # While tensor cores multiply 16 steps, the threads decode the next.
            comptime for half in range(_BLOCK_STEPS // _MMA_STEPS):
                var weights = StaticTuple[SIMD[.uint32, 4], Self.num_mmas](fill=0)
                comptime for mma in range(Self.num_mmas):
                    weights[mma] = _written(Self.fragment[block, half](codes[mma], scales[mma]))
                wgmma_fence_aligned()
                comptime first_step = block * _BLOCK_STEPS + half * _MMA_STEPS
                var steps_desc = lhs_desc + first_step * Self.mma_columns * size_of[BFloat16]()
                comptime for mma in range(Self.num_mmas):
                    self.sums[i][mma] = wgmma_async[
                        _MMA_ROWS,
                        Self.mma_columns,
                        _MMA_STEPS,
                        a_type=.bfloat16,
                        b_type=.bfloat16,
                    ](bitcast[.bfloat16, 8](weights[mma]), steps_desc, self.sums[i][mma])
                wgmma_commit_group_sync()
                # The registers of the weights are only free once the instructions are done. Waiting
                # for those before these keeps two times 16 steps in registers, not a whole page. For
                # more than 4 instructions, which only tiles with two shares have, even that spills.
                wgmma_wait_group_sync[1 if Self.num_mmas <= 4 else 0]()
        # In the next call the same registers get other weights, but only after its loads, which the
        # compiler keeps behind this.
        wgmma_wait_group_sync()

    @inline(.always)
    def load_codes[block: Int](self, rhs: MutPointer[UInt32, _, address_space=_]) -> Self.Words:
        """Loads the codes that this thread decodes of block `block` of its shares."""
        var codes = Self.Words(fill=0)
        var word_in_block = self.tid_in_wg & (BLOCK_WORDS - 1)
        comptime for mma in range(Self.num_mmas):
            var share, col = self._share_and_column(mma)
            var row = (share * Self.own_blocks + block) * BLOCK_WORDS + word_in_block
            codes[mma] = load_aligned[2](rhs, row * Self.cols + col)
        return codes

    @inline(.always)
    def load_scales(self, rhs: MutPointer[UInt32, _, address_space=_]) -> Self.Words:
        """Loads the scales of this thread's columns. The lowest byte is for the first block of the
        share that the thread has in an instruction."""
        var scales = Self.Words(fill=0)
        comptime for mma in range(Self.num_mmas):
            var share, col = self._share_and_column(mma)
            var words = load_aligned[2](rhs, SCALE_WORD * Self.cols + col)
            scales[mma] = words >> UInt32(8 * Self.own_blocks * share)
        return scales

    @staticmethod
    @inline(.always)
    def fragment[
        block: Int, half: Int
    ](codes: SIMD[.uint32, 2], scales: SIMD[.uint32, 2]) -> SIMD[.uint32, 4]:
        """Returns this thread's registers of the weights for one of the two instructions of a
        block, in the order in which `wgmma.mma_async` takes them. Each has two numbers of bf16."""
        var factors = pair_factors[block](scales)
        var registers = SIMD[.uint32, 4](0)
        comptime for r in range(4):
            comptime column = r % 2
            var pair = decode_pair[2 * half + r // 2](codes[column])
            registers[r] = bitcast[.uint32, 1](pair * bitcast[.bfloat16, 2](factors[column]))
        return registers

    @inline(.always)
    def _share_and_column(self, mma: Int) -> Tuple[Int, Int]:
        """Returns the share that this thread has in instruction `mma`, and the first of its two
        neighbouring columns."""
        var warp = self.tid_in_wg >> 5
        var g = (self.tid_in_wg & (WARP_SIZE - 1)) >> 2
        var column = UInt(mma * _MMA_ROWS + warp * 16 + g * 2)
        return (Int(column // UInt(Self.cols)), Int(column % UInt(Self.cols)))

    @inline(.always)
    def store(self, dst: MutPointer[Float32, _, address_space=_]):
        """Writes this thread's elements of the shares to SMEM, where `total` finds them."""
        comptime for mma in range(Self.num_mmas):
            var share, first_col = self._share_and_column(mma)
            comptime for cell in range(Self.mma_columns // 2):
                # Elements 2 and 3 of every four are in row `g + 8`, which is the second column.
                var col = first_col + (cell >> 1) % 2
                var row = wgmma_fragment_coord[cell](0, 1, 0, self.tid_in_wg)[1] - share * Self.rows
                if 0 <= row and row < Self.rows:
                    comptime for i in range(Self.num_products):
                        var at = ((i * Self.num_shares + share) * Self.rows + row) * Self.cols + col
                        dst[unsafe_offset=at] = self.sums[i][mma][cell]

    @staticmethod
    @inline(.always)
    def total[
        i: Int
    ](src: MutPointer[Float32, _, address_space=_], row: Int, vec: Int) -> SIMD[
        .float32, SUM_COLUMNS
    ]:
        """Returns the sum over all shares of 4 columns of product `i`, once all are stored."""
        return total_of_shares[Self.rows, Self.cols, Self.num_shares, i](src, row, vec)


@inline(.always)
def _written(registers: SIMD[.uint32, 4]) -> SIMD[.uint32, 4]:
    """Returns `registers`, and keeps the compiler from computing them later than here.

    `wgmma.fence` orders writes of registers before the instructions that read them. The compiler does
    not know that, and could move the arithmetic behind the fence.
    """
    var written = registers
    comptime for r in range(4):
        written[r] = inlined_assembly["", UInt32, constraints="=r,0", has_side_effect=True](
            registers[r]
        )
    return written
