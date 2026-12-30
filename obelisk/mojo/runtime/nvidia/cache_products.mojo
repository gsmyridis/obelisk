"""The two matrix products of attention, on the tensor cores of Hopper.

For the query heads that share a KV head, attention to cached tokens is two products with a softmax in
between:

```text
scores        [tokens, heads] = keys   [tokens, dims] @ queries [dims, heads]
weighted sums [dims, heads]   = values [tokens, dims]ᵀ @ weights [tokens, heads]
```

`wgmma.mma_async` computes 64 rows of either, for as few as 8 columns. TMA brings keys and values into
SMEM as pages that both read as they are. Threads only write the queries and the weights, which are
small.

**One owner per head.** A thread holds elements of the scores of two tokens and `heads // 4` heads, and
afterwards elements of the weighted sums of two dimensions and the same heads. So whatever a thread
knows about a head, such as its peak, serves both products.

**Weights are not rounded.** Tensor cores take 16 bits, and a weight is an `f32`. Its 24 significant bits
are cut into three numbers of `bf16` with 8 bits each, which add up to it exactly. The instruction
multiplies all three, as three columns, and the results are added.
"""

from std.memory import bitcast
from std.sys import size_of
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.compute.mma import (
    WGMMADescriptor,
    wgmma_async,
    wgmma_commit_group_sync,
    wgmma_fence_aligned,
    wgmma_wait_group_sync,
)
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.memory import AddressSpace

from .aligned import store_aligned

comptime CACHE_ROWS = 64
"""Tokens that a warpgroup processes at once, and the elements of a head."""

comptime _MMA_STEPS = 16
comptime _CORE_COLUMNS = 8
comptime _CORE_STEPS = 8
"""An operand in SMEM consists of core matrices: 8 columns with 16 bytes of consecutive steps each."""

comptime _WEIGHT_PARTS = 3
comptime _ROW_BYTES = CACHE_ROWS * size_of[BFloat16]()
"""A token's keys or values. As many bytes as the swizzle of TMA permutes."""


struct CacheProducts[num_heads: Int](TrivialRegisterPassable):
    """The products of one warpgroup, for 64 tokens and `num_heads` heads of 64 elements."""

    comptime own_heads = Self.num_heads // 4
    """Heads that a thread has elements of."""
    comptime Heads = SIMD[.float32, Self.own_heads]
    comptime Rows = StaticTuple[Self.Heads, 2]
    """A thread's elements of a result, in the rows that `row` returns."""

    comptime query_elems = CACHE_ROWS * Self.num_heads
    """Elements that `store_query` writes for all heads."""
    comptime weight_elems = CACHE_ROWS * Self.num_heads * _WEIGHT_PARTS
    """Elements that `store_weights` writes for the 64 tokens of a warpgroup."""

    # -------------------------------------------------------------------
    # Which elements a thread has
    # -------------------------------------------------------------------

    @staticmethod
    @inline(.always)
    def head[i: Int](tid_in_wg: Int) -> Int:
        """Returns the head that element `i` of `Heads` belongs to."""
        return i // 2 * _CORE_COLUMNS + (tid_in_wg & 3) * 2 + i % 2

    @staticmethod
    @inline(.always)
    def row[half: Int](tid_in_wg: Int) -> Int:
        """Returns the token of a score, or the dimension of a weighted sum, in element `half` of
        `Rows`."""
        return (tid_in_wg >> 5) * 16 + ((tid_in_wg & (WARP_SIZE - 1)) >> 2) + 8 * half

    # -------------------------------------------------------------------
    # Operands that threads write
    # -------------------------------------------------------------------

    @staticmethod
    @inline(.always)
    def operand_at(step: Int, column: Int, num_columns: Int) -> Int:
        """Returns where the right operand of a product has its element in row `step` and `column`.
        """
        var core = (step // _CORE_STEPS) * (num_columns // _CORE_COLUMNS) + column // _CORE_COLUMNS
        var in_core = (column % _CORE_COLUMNS) * _CORE_STEPS + step % _CORE_STEPS
        return core * _CORE_COLUMNS * _CORE_STEPS + in_core

    @staticmethod
    @inline(.always)
    def store_query[
        E: SIMDLength, //
    ](
        dst: MutPointer[BFloat16, _, address_space=_],
        head: Int,
        first_dim: Int,
        elems: SIMD[.float32, E],
    ):
        """Writes `E` consecutive elements of the query of `head`, which must be numbers of `bf16`.
        """
        comptime assert _CORE_STEPS % Int(E) == 0, "the elements must lie in one core matrix"
        store_aligned[Int(E)](
            dst, Self.operand_at(first_dim, head, Self.num_heads), elems.cast[.bfloat16]()
        )

    @staticmethod
    @inline(.always)
    def store_weights(
        dst: MutPointer[BFloat16, _, address_space=_], tid_in_wg: Int, weights: Self.Rows
    ):
        """Writes the weights of this thread's tokens and heads. All threads of the warpgroup call this.
        """
        comptime for half in range(2):
            var parts = split_weights(weights[half])
            comptime for i in range(Self.own_heads):
                comptime for part in range(_WEIGHT_PARTS):
                    var at = Self.operand_at(
                        Self.row[half](tid_in_wg),
                        part * Self.num_heads + Self.head[i](tid_in_wg),
                        _WEIGHT_PARTS * Self.num_heads,
                    )
                    dst[unsafe_offset=at] = parts[part][i]

    # -------------------------------------------------------------------
    # Products
    #
    # All threads of the warpgroup call these. They return when the tensor cores no longer read for the
    # calling warp, which says nothing about the other warps.
    # -------------------------------------------------------------------

    @staticmethod
    @inline(.always)
    def scores(
        keys: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
        queries: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
    ) -> Self.Rows:
        """Returns the products of 64 keys with the queries.

        Args:
            keys: `[64 tokens, 64]`, as TMA copies them with a swizzle of 128 bytes.
            queries: What `store_query` wrote.
        """
        # In units of 16 bytes: from 8 tokens to the next 8. The steps lie in one row.
        var keys_desc = WGMMADescriptor[.bfloat16].create[
            8 * _ROW_BYTES // 16, 1, TensorMapSwizzle.SWIZZLE_128B
        ](keys)
        comptime step_bytes = _MMA_STEPS * size_of[BFloat16]()
        return Self._rows(Self._multiply[1, "row", step_bytes](keys_desc, queries))

    @staticmethod
    @inline(.always)
    def weighted_sums(
        values: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
        weights: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
    ) -> Self.Rows:
        """Returns the sums of 64 values, times the weights of each head.

        Args:
            values: `[64 tokens, 64]`, as TMA copies them with a swizzle of 128 bytes.
            weights: What `store_weights` wrote.
        """
        # The same page as for the keys, but here the tokens are the steps. The other distance would
        # only matter for rows of more than 128 bytes.
        var values_desc = WGMMADescriptor[.bfloat16].create[
            8 * _ROW_BYTES // 16, 0, TensorMapSwizzle.SWIZZLE_128B
        ](values)
        comptime step_bytes = _MMA_STEPS * _ROW_BYTES
        return Self._rows(Self._multiply[_WEIGHT_PARTS, "col", step_bytes](values_desc, weights))

    @staticmethod
    @inline(.always)
    def _multiply[
        num_parts: Int, layout_a: StaticString, step_bytes: Int
    ](
        lhs: WGMMADescriptor[.bfloat16],
        rhs: MutPointer[BFloat16, _, address_space=AddressSpace.shared],
    ) -> StaticTuple[Float32, num_parts * Self.num_heads // 2]:
        """Multiplies 64 steps. `step_bytes` is from 16 steps of the left operand to the next 16."""
        comptime columns = num_parts * Self.num_heads
        comptime assert Self.num_heads % _CORE_COLUMNS == 0, "WGMMA computes multiples of 8 columns"
        var rhs_desc = WGMMADescriptor[.bfloat16].create[_CORE_COLUMNS, columns](rhs)
        var sums = StaticTuple[Float32, columns // 2](fill=0.0)
        wgmma_fence_aligned()
        comptime for i in range(CACHE_ROWS // _MMA_STEPS):
            sums = wgmma_async[
                CACHE_ROWS,
                columns,
                _MMA_STEPS,
                a_type=.bfloat16,
                b_type=.bfloat16,
                layout_a=layout_a,
            ](
                lhs + i * step_bytes,
                rhs_desc + i * _MMA_STEPS * columns * size_of[BFloat16](),
                sums,
            )
        wgmma_commit_group_sync()
        wgmma_wait_group_sync()
        return sums

    @staticmethod
    @inline(.always)
    def _rows[n: Int, //](registers: StaticTuple[Float32, n]) -> Self.Rows:
        """Sorts the registers of an instruction by row and head, and adds the parts up. See
        `wgmma_fragment_coord` for their order."""
        comptime num_parts = 2 * n // Self.num_heads
        var rows = Self.Rows(fill=0.0)
        comptime for half in range(2):
            comptime for i in range(Self.own_heads):
                comptime for part in range(num_parts):
                    comptime chunk = part * (Self.num_heads // _CORE_COLUMNS) + i // 2
                    rows[half][i] += registers[4 * chunk + 2 * half + i % 2]
        return rows


@inline(.always)
def split_weights[
    n: SIMDLength, //
](weights: SIMD[.float32, n]) -> StaticTuple[SIMD[.bfloat16, n], _WEIGHT_PARTS]:
    """Returns numbers of `bf16` whose sum is exactly `weights`, which must not be negative."""
    var parts = StaticTuple[SIMD[.bfloat16, n], _WEIGHT_PARTS](fill=0)
    var rest = weights
    comptime for part in range(_WEIGHT_PARTS):
        # The upper half of an f32 is the bf16 with its first 8 significant bits. So each part takes 8 of
        # the 24 bits, and the difference has fewer and is exact.
        var upper = bitcast[.float32, n](bitcast[.uint32, n](rest) & 0xFFFF0000)
        parts[part] = upper.cast[.bfloat16]()
        rest -= upper
    return parts
