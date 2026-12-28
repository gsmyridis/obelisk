"""Matrix products on Blackwell, which accumulate in tensor memory instead of in registers.

Tensor memory has 128 lanes by 512 columns of 32-bit cells per SM. One thread issues the products
of a whole CTA. Afterwards the threads of a warpgroup read the result, and each warp only reaches a
quarter of the lanes. How the rows of a product map to lanes depends on its height `BM`:

    BM     lanes of warp w (of 0..4) in use   rows of warp w         threads per row
    128    32 w .. 32 w + 31                  32 w .. 32 w + 31      1
    64     32 w .. 32 w + 15                  16 w .. 16 w + 15      2

A product takes one column of tensor memory per column of the result. "PTX ISA", section "Tensor
Memory", defines the layouts: D for 128 rows and F for 64.
"""

from std.memory import stack_allocation as smem_array
from layout import Coord
from max.gpu.compute.arch.mma_nvidia_sm100 import (
    MMASmemDescriptor,
    UMMAInsDescriptor,
    UMMAKind,
    mma,
)
from max.gpu.compute.arch.tcgen05 import (
    tcgen05_alloc,
    tcgen05_dealloc,
    tcgen05_ld,
    tcgen05_load_wait,
    tcgen05_release_allocation_lock,
)
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from .tiles import row_sum_lane, wgmma_fragment_coord

comptime LOAD_COLUMNS = 32
"""Columns that a thread reads at once. More would keep more registers in use, fewer take more
instructions. Not tuned."""

comptime MMA_K = 16
"""The depth of one `tcgen05.mma` on 16-bit elements."""

comptime PANEL_BYTES = 128
"""The width of a swizzled panel."""


# =======================================================================
# Allocation
# =======================================================================


@inline(.always)
def allocate_tensor_memory[num_columns: Int](warp_id: Int) -> UInt32:
    """Allocates tensor memory for a kernel and returns its address to every thread.

    All threads of the CTA must call this.

    Parameters:
        num_columns: The columns to allocate: a power of two from 32 to 512.
    """
    # Only shared memory carries the address from the allocating warp to the others.
    var address = smem_array[1, UInt32, address_space=AddressSpace.shared]()
    if warp_id == 0:
        tcgen05_alloc[1](address, UInt32(num_columns))
        tcgen05_release_allocation_lock[1]()
    barrier()
    return address[]


@inline(.always)
def free_tensor_memory[num_columns: Int](address: UInt32, warp_id: Int):
    """Frees what `allocate_tensor_memory` returned, which must happen before a kernel exits.

    All threads of the CTA must call this, once they are done with the tensor memory.
    """
    barrier()
    if warp_id == 0:
        tcgen05_dealloc[1](address, UInt32(num_columns))


# =======================================================================
# Products
# =======================================================================


@inline(.always)
def lhs_step_offset[BM: Int](step: Int) -> Int:
    """The byte offset in a K-major page of `BM` rows of the 16 columns from `16 * step` on."""
    comptime steps_per_panel = PANEL_BYTES // (2 * MMA_K)
    var panel = step // steps_per_panel
    return panel * BM * PANEL_BYTES + (step % steps_per_panel) * 2 * MMA_K


@inline(.always)
def rhs_step_offset(step: Int) -> Int:
    """The byte offset in an MN-major page of the 16 rows from `16 * step` on."""
    return step * MMA_K * PANEL_BYTES


@inline(.always)
def multiply_pages[
    dtype: DType, BM: Int, BN: Int, BK: Int
](
    a: MutPointer[UInt8, _, address_space=AddressSpace.shared],
    b: MutPointer[UInt8, _, address_space=AddressSpace.shared],
    product: UInt32,
    accumulate: Bool,
):
    """Starts the product of two pages. One thread of the CTA calls this.

    The products of one page are started without a wait. They finish in order, because they have
    the same shape and add to the same cells.

    Parameters:
        dtype: The element type of the pages, a 16-bit float.
        BM: The rows of the result, 64 or 128.
        BN: The columns of the result.
        BK: The columns of `a` and rows of `b`.

    Args:
        a: The page `[BM, BK]`, K-major and swizzled by 128 bytes.
        b: The page `[BK, BN]`, MN-major and swizzled by 128 bytes.
        product: Where the product is in tensor memory.
        accumulate: Whether to add to what is there. Otherwise it is overwritten.
    """
    # Bytes from one group of 8 rows to the next: of A along M, and of B along K.
    comptime GROUP_BYTES = 8 * PANEL_BYTES
    # From one panel of B to the next, along N. Zero if there is only one.
    comptime B_PANEL_STRIDE = BK * PANEL_BYTES if 2 * BN > PANEL_BYTES else 0
    # The hardware ignores the leading stride of a swizzled K-major page. Its smallest value.
    comptime UNUSED_STRIDE = 16
    var a_desc = MMASmemDescriptor.create[
        GROUP_BYTES, UNUSED_STRIDE, TensorMapSwizzle.SWIZZLE_128B
    ](a)
    var b_desc = MMASmemDescriptor.create[
        GROUP_BYTES, B_PANEL_STRIDE, TensorMapSwizzle.SWIZZLE_128B
    ](b)
    # `transpose_b=False` is what `max.gpu` calls an MN-major B.
    var instruction = UMMAInsDescriptor[UMMAKind.KIND_F16].create[
        DType.float32,
        dtype,
        dtype,
        Coord(UInt32(BM), UInt32(BN)),
        transpose_b=False,
    ]()
    comptime for step in range(BK // MMA_K):
        mma[1](
            a_desc + lhs_step_offset[BM](step),
            b_desc + rhs_step_offset(step),
            product,
            instruction,
            c_scale=UInt32(1) if step > 0 or accumulate else UInt32(0),
        )


comptime SWAPPED_COLUMNS = 16
"""The columns of tensor memory that one `multiply_swapped_pages` takes."""


@inline(.always)
def swapped_atom[rows: Int]() -> Int:
    """Returns how many rows a left operand with `rows` rows, at most 16, takes in SMEM for
    `multiply_swapped_pages`. Swizzled operands consist of groups of 8 rows."""
    return 8 if rows <= 8 else 16


@inline(.always)
def swapped_rows[BN: Int]() -> Int:
    """Returns the height of the product that `multiply_swapped_pages` computes for `BN` columns of
    the result. Rows from `BN` on hold garbage."""
    return 64 if BN <= 64 else 128


@inline(.always)
def swapped_panel[BN: Int]() -> Int:
    """Returns the columns in a panel of a page with `BN` columns: the most that divide it."""
    return 64 if BN % 64 == 0 else 32 if BN % 32 == 0 else 16


@inline(.always)
def swapped_swizzle[BN: Int]() -> TensorMapSwizzle:
    """Returns the swizzle of a page with `BN` columns, which spans one row of a panel."""
    comptime panel = swapped_panel[BN]()
    return (
        TensorMapSwizzle.SWIZZLE_128B if panel
        == 64 else TensorMapSwizzle.SWIZZLE_64B if panel
        == 32 else TensorMapSwizzle.SWIZZLE_32B
    )


@inline(.always)
def multiply_swapped_pages[
    dtype: DType, rows: Int, BN: Int, BK: Int
](
    rhs: MutPointer[UInt8, _, address_space=AddressSpace.shared],
    lhs: MutPointer[UInt8, _, address_space=AddressSpace.shared],
    product: UInt32,
    accumulate: Bool,
):
    """Starts the transposed product of two pages, `rhs^T * lhs^T`. One thread calls this.

    The hardware computes at least 64 rows but as few as 16 columns. So a left operand with few
    rows takes the place of the right one, and less of the product is padding.

    Up to 63 columns behind the page `rhs` are read, for rows of the product that nobody uses.

    Parameters:
        dtype: The element type of the pages, a 16-bit float.
        rows: The rows of `lhs`, at most 16.
        BN: The columns of `rhs`, a multiple of 16.
        BK: The columns of `lhs` and rows of `rhs`, a multiple of 64.

    Args:
        rhs: The page `[BK, BN]`, MN-major and swizzled by `swapped_swizzle[BN]()`.
        lhs: The page `[swapped_atom[rows](), BK]`, K-major and swizzled by 128 bytes.
        product: Where the product is in tensor memory. For every 128 columns of the result it has
            `SWAPPED_COLUMNS` columns.
        accumulate: Whether to add to what is there. Otherwise it is overwritten.
    """
    comptime panel_elems = swapped_panel[BN]()
    comptime panel_bytes = 2 * panel_elems
    comptime atom = swapped_atom[rows]()
    # With at most 8 rows, the hardware reads them twice instead of 8 rows of padding.
    comptime group_bytes = 8 * PANEL_BYTES if atom == 16 else 0
    comptime unused_stride = 16
    var b_desc = MMASmemDescriptor.create[
        group_bytes, unused_stride, TensorMapSwizzle.SWIZZLE_128B
    ](lhs)
    comptime for first in range(0, BN, 128):
        var a_desc = MMASmemDescriptor.create[
            8 * panel_bytes, BK * panel_bytes, swapped_swizzle[BN]()
        ](rhs.unsafe_offset(first * BK * 2))
        # In `max.gpu`, `transpose_a=True` is an MN-major A and `transpose_b=True` a K-major B.
        var instruction = UMMAInsDescriptor[UMMAKind.KIND_F16].create[
            DType.float32,
            dtype,
            dtype,
            Coord(UInt32(swapped_rows[BN - first]()), UInt32(SWAPPED_COLUMNS)),
            transpose_a=True,
            transpose_b=True,
        ]()
        comptime for step in range(BK // MMA_K):
            mma[1](
                a_desc + step * MMA_K * panel_bytes,
                b_desc + lhs_step_offset[atom](step),
                product + UInt32(first // 128 * SWAPPED_COLUMNS),
                instruction,
                c_scale=UInt32(1) if step > 0 or accumulate else UInt32(0),
            )


# =======================================================================
# Reading a product
# =======================================================================


comptime cells_per_load[BM: Int, columns: Int = LOAD_COLUMNS]: Int = BM * columns // 128
"""Elements of a product of `BM` rows that one thread gets from `load_product`."""


@inline(.always)
def load_product[
    BM: Int, columns: Int = LOAD_COLUMNS
](product: UInt32, first_column: Int, tid_in_wg: Int) -> Array[
    Float32, cells_per_load[BM, columns]
]:
    """Starts to read this thread's elements of the `columns` columns from `first_column` on.

    All threads of a warpgroup must call this. The values are there after `tcgen05_load_wait`.
    `product_coord` says which elements they are.
    """
    # An address is a lane in its upper 16 bits and a column in the lower. Each warp names the
    # first of its own 32 lanes, as "PTX ISA" asks for in "Access restrictions".
    var warp_in_wg = UInt32(tid_in_wg >> 5)
    var address = product + UInt32(first_column) + (warp_in_wg << (16 + 5))
    comptime if BM == 128:
        return tcgen05_ld[
            datapaths=32,
            bits=32,
            repeat=columns,
            dtype=DType.float32,
            pack=False,
            width=cells_per_load[BM, columns],
        ](address)
    else:
        comptime assert BM == 64, "a product has 64 or 128 rows"
        return tcgen05_ld[
            datapaths=16,
            bits=256,
            repeat=columns // 8,
            dtype=DType.float32,
            pack=False,
            width=cells_per_load[BM, columns],
        ](address)


@inline(.always)
def product_coord[BM: Int, cell: Int](first_column: Int, tid_in_wg: Int) -> Tuple[Int, Int]:
    """The row and column of element `cell` of what `load_product` returned."""
    comptime if BM == 128:
        return (tid_in_wg, first_column + cell)
    else:
        # The same order as in the registers of a WGMMA on Hopper.
        var at = wgmma_fragment_coord[cell](0, 1, 0, tid_in_wg)
        return (at[0], first_column + at[1])


@inline(.always)
def store_swapped_product[
    rows: Int, cols: Int
](product: UInt32, tid_in_wg: Int, dst: MutPointer[Float32, _, address_space=AddressSpace.shared],):
    """Reads a product of `multiply_swapped_pages` and writes it to SMEM the right way around.

    All threads of a warpgroup call this, after the product is done.

    Parameters:
        rows: The rows of the result.
        cols: The columns of the result.

    Args:
        product: Where the product is in tensor memory.
        tid_in_wg: The index of the thread in its warpgroup.
        dst: The result, `[rows, cols]` and row-major.
    """
    comptime columns = swapped_atom[rows]()
    comptime for first in range(0, cols, 128):
        comptime BM = swapped_rows[cols - first]()
        var cells = load_product[BM, columns](
            product + UInt32(first // 128 * SWAPPED_COLUMNS), 0, tid_in_wg
        )
        tcgen05_load_wait()
        comptime for cell in range(cells_per_load[BM, columns]):
            var at = product_coord[BM, cell](0, tid_in_wg)
            if first + at[0] < cols and at[1] < rows:
                dst[unsafe_offset=at[1] * cols + first + at[0]] = cells[cell]


# =======================================================================
# Row sums of the left operand
#
# While the products run, the consumer threads sum `f(A[m, :])`. A row is summed within the warp
# that later reads its products.
# =======================================================================


comptime threads_per_row[BM: Int] = 128 // BM
"""Threads that share the sum of one row."""


@inline(.always)
def shared_row_offset[BM: Int, panel_elems: Int, vec: Int](tid_in_wg: Int) -> Int:
    """The element offset of the `vec`-th 16-byte vector of this thread's share of its row
    `tid_in_wg // threads_per_row[BM]`.

    `SWIZZLE_128B` only permutes 16-byte chunks within a panel row, which leaves the sum over the
    row unchanged, so the page is read as if it were not swizzled.

    Parameters:
        BM: The rows of the page.
        panel_elems: Elements in 128 bytes.
        vec: Counts this thread's vectors: `8 / threads_per_row` in every panel.
    """
    comptime vecs_per_panel = 8 // threads_per_row[BM]
    comptime panel = vec // vecs_per_panel
    var row = tid_in_wg // threads_per_row[BM]
    var share = tid_in_wg % threads_per_row[BM]
    var vec_in_row = share * vecs_per_panel + vec % vecs_per_panel
    return (panel * BM + row) * panel_elems + vec_in_row * (panel_elems // 8)


@inline(.always)
def full_row_sum[BM: Int](share: Float32) -> Float32:
    """Adds the shares of the threads that sum the same row. Each of them gets the sum."""
    comptime if BM == 128:
        return share
    else:
        return share + warp.shuffle_xor(share, UInt32(1))


@inline(.always)
def row_sum_of_cells[BM: Int](share: Float32, tid_in_wg: Int) -> SIMD[.float32, 2]:
    """The sums of the rows that this thread reads with `load_product`. That of element `cell` is
    in lane `(cell >> 1) & 1`."""
    var full = full_row_sum[BM](share)
    comptime if BM == 128:
        return SIMD[.float32, 2](full)
    else:
        var row = (tid_in_wg & 31) >> 2
        return SIMD[.float32, 2](
            warp.shuffle_idx(full, UInt32(row_sum_lane(row))),
            warp.shuffle_idx(full, UInt32(row_sum_lane(row + 8))),
        )
