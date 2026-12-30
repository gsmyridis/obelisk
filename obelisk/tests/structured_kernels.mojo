"""Checks the attention, argmax, top-k, gather and few-row product kernels on this machine's GPU against the CPU
reference. They use no tensor cores, so any GPU with 32-wide warps will do.

What can go wrong is which warp or lane handles which token, column or element, so the shapes
below leave some warps, steps or slices with nothing to do. `test_emitted_mojo.py` runs this file.
"""

from std.random import random_float64, seed
from std.sys import CompilationTarget, has_accelerator
from std.testing import assert_equal
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from layout.tma_async import SharedMemBarrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.nvidia.tma import TMADescriptor
from max.gpu.memory import AddressSpace, external_memory
from runtime.nvidia import (
    SUM_COLUMNS,
    FewRowSums,
    argmax_rows,
    argmax_rows_merge,
    argmax_rows_split,
    decode_attention,
    decode_attention_merge,
    decode_attention_split,
    few_row_sum,
    gather_rows,
    load_aligned,
    store_aligned,
    top_k_softmax_rows,
)
from runtime.host import read_as_f32
from runtime.testing import (
    assert_rows_close,
    fill_rope_tables,
    reference_argmax_rows,
    reference_decode_attn,
    reference_gather_rows,
    reference_top_k_indices,
    reference_top_k_probs,
)

comptime BF16 = DType.bfloat16
comptime BF16Ptr = MutPointer[Scalar[BF16], MutAnyOrigin]
comptime F32Ptr = MutPointer[Float32, MutAnyOrigin]
comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]

comptime THREADS_PER_CTA = 384
comptime NUM_WARPS = 8
comptime FIRST_WARP = 4
"""The kernels leave the first warps of a CTA to other roles, as megakernels do."""
comptime WIDE_HEAD_WINDOW = 4 if CompilationTarget.is_macos() else 8
"""The window for heads of 128 elements. On an M4 Max, a window of 8 with such heads gives wrong
results: the queries change in registers although nothing writes to them, and narrower heads are
right with every window. It looks like a fault of the Metal compiler with many registers in use."""

comptime SCALE = Float32(0.0883883)
comptime EPS = Float32(1e-6)


comptime FEW_ROW_STEPS = 128
"""Steps per page of the products with few rows."""


# =======================================================================
# Kernels: one Task per CTA
# =======================================================================


@inline(.always)
def shared_memory(zero: Int64) -> MutPointer[Float32, MutAnyOrigin, address_space=.shared]:
    """The CTA's shared memory. `zero` is 0: without it the offsets into shared memory are
    compile-time constants, which crash Mojo's Metal backend."""
    return external_memory[
        Float32, address_space=AddressSpace.shared, alignment=128
    ]().unsafe_offset(Int(zero))


def no_wait():
    """The input is there before the kernel starts."""
    pass


# Attention runs here without a ring of pages, because only NVIDIA GPUs have TMA. So its arguments for
# descriptors and mbarriers get pointers that nothing reads.


def attention[
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    has_sinks: Bool,
    sliding_window: Int,
    window: Int,
    tokens_at_once: Int,
](
    qkv: BF16Ptr,
    k_cache: BF16Ptr,
    v_cache: BF16Ptr,
    cos: F32Ptr,
    sin: F32Ptr,
    pos: I32Ptr,
    q_norm: BF16Ptr,
    k_norm: BF16Ptr,
    sinks: BF16Ptr,
    dst: BF16Ptr,
    s_max: Int64,
    zero: Int64,
):
    var row = block_idx.x // num_kv_heads
    decode_attention[
        BF16,
        num_heads,
        num_kv_heads,
        head_dim,
        has_qk_norm,
        has_sinks,
        sliding_window,
        NUM_WARPS,
        FIRST_WARP,
        window,
        tokens_at_once,
        0,
        False,
    ](
        qkv,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        q_norm,
        k_norm,
        sinks,
        dst,
        k_cache.unsafe_bitcast[TMADescriptor](),
        shared_memory(zero).unsafe_bitcast[SharedMemBarrier](),
        shared_memory(zero),
        row,
        row + 1,
        Int(s_max),
        block_idx.x % num_kv_heads,
        SCALE,
        EPS,
        thread_idx.x,
        no_wait,
    )


def attention_split[
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    has_sinks: Bool,
    sliding_window: Int,
    window: Int,
    tokens_at_once: Int,
    num_splits: Int,
](
    qkv: BF16Ptr,
    k_cache: BF16Ptr,
    v_cache: BF16Ptr,
    cos: F32Ptr,
    sin: F32Ptr,
    pos: I32Ptr,
    q_norm: BF16Ptr,
    k_norm: BF16Ptr,
    sinks: BF16Ptr,
    partial: F32Ptr,
    s_max: Int64,
    zero: Int64,
):
    var tile = block_idx.x // num_splits
    decode_attention_split[
        BF16,
        num_heads,
        num_kv_heads,
        head_dim,
        has_qk_norm,
        has_sinks,
        sliding_window,
        NUM_WARPS,
        FIRST_WARP,
        window,
        tokens_at_once,
        0,
        False,
        num_splits,
    ](
        qkv,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        q_norm,
        k_norm,
        sinks,
        partial,
        k_cache.unsafe_bitcast[TMADescriptor](),
        shared_memory(zero).unsafe_bitcast[SharedMemBarrier](),
        shared_memory(zero),
        tile // num_kv_heads,
        Int(s_max),
        tile % num_kv_heads,
        tile,
        block_idx.x % num_splits,
        SCALE,
        EPS,
        thread_idx.x,
        no_wait,
    )


def attention_merge[
    num_heads: Int, num_kv_heads: Int, head_dim: Int, num_splits: Int
](partial: F32Ptr, dst: BF16Ptr, zero: Int64):
    var tile = block_idx.x
    decode_attention_merge[
        BF16, num_heads, num_kv_heads, head_dim, NUM_WARPS, FIRST_WARP, num_splits
    ](
        partial,
        dst,
        shared_memory(zero),
        tile // num_kv_heads,
        tile % num_kv_heads,
        tile,
        thread_idx.x,
    )


def argmax(logits: BF16Ptr, dst: I32Ptr, cols: Int64, zero: Int64):
    var smem = shared_memory(zero)
    var row = block_idx.x
    argmax_rows[BF16, 8, NUM_WARPS, FIRST_WARP, 4](
        logits,
        dst,
        smem,
        smem.unsafe_offset(64).unsafe_bitcast[Int32](),
        row,
        row + 1,
        Int(cols),
        thread_idx.x,
    )


def argmax_split[
    num_splits: Int
](logits: BF16Ptr, pvals: F32Ptr, pidxs: I32Ptr, cols: Int64, zero: Int64):
    var smem = shared_memory(zero)
    var row = block_idx.x // num_splits
    var split_idx = block_idx.x % num_splits
    argmax_rows_split[BF16, 8, NUM_WARPS, FIRST_WARP, 4, num_splits](
        logits,
        pvals,
        pidxs,
        smem,
        smem.unsafe_offset(64).unsafe_bitcast[Int32](),
        row,
        Int(cols),
        split_idx,
        thread_idx.x,
    )


def argmax_merge[num_splits: Int](pvals: F32Ptr, pidxs: I32Ptr, dst: I32Ptr):
    argmax_rows_merge[FIRST_WARP, num_splits](pvals, pidxs, dst, block_idx.x, thread_idx.x)


def top_k_softmax[cols: Int, k: Int, num_rows: Int](logits: BF16Ptr, probs: F32Ptr, dst: I32Ptr):
    top_k_softmax_rows[BF16, cols, k, NUM_WARPS, FIRST_WARP](
        logits, probs, dst, 0, num_rows, thread_idx.x
    )


def gather(table: BF16Ptr, indices: I32Ptr, dst: BF16Ptr, cols: Int64):
    var row = block_idx.x
    gather_rows[BF16, DType.int32, 8, NUM_WARPS, FIRST_WARP](
        table, indices, dst, row, row + 1, Int(cols), thread_idx.x
    )


# =======================================================================
# Checks
# =======================================================================


def check_attention[
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    window: Int = WIDE_HEAD_WINDOW,
    num_splits: Int = 1,
    has_sinks: Bool = False,
    sliding_window: Int = 0,
    tokens_at_once: Int = window,
](ctx: DeviceContext, s_max: Int, positions: List[Int32]) raises:
    """One decoding step with a new token at `positions[r]` in each row, whole or as Split-KV."""
    comptime kv_stride = num_kv_heads * head_dim
    var num_rows = len(positions)
    var qkv = random_buffer(ctx, num_rows * (num_heads + 2 * num_kv_heads) * head_dim, 1.0)
    var k_cache = random_buffer(ctx, num_rows * s_max * kv_stride, 1.0)
    var v_cache = random_buffer(ctx, num_rows * s_max * kv_stride, 1.0)
    var q_norm = random_buffer(ctx, head_dim, 1.5)
    var k_norm = random_buffer(ctx, head_dim, 1.5)
    # As large as the scores, so that a sink changes the result.
    var sinks = random_buffer(ctx, num_heads, 4.0)
    var cos = ctx.enqueue_create_buffer[.float32](s_max * head_dim // 2)
    var sin = ctx.enqueue_create_buffer[.float32](s_max * head_dim // 2)
    fill_rope_tables(cos, sin, s_max, head_dim // 2)
    var pos = int_buffer(ctx, positions)
    var dst = ctx.enqueue_create_buffer[BF16](num_rows * num_heads * head_dim)
    dst.enqueue_fill(0.0)

    # The reference appends the new token to its own copy of the caches.
    var expected_k_cache = read_as_f32(k_cache)
    var expected_v_cache = read_as_f32(v_cache)
    var expected = reference_decode_attn[BF16](
        read_as_f32(qkv),
        expected_k_cache,
        expected_v_cache,
        read_as_f32(cos),
        read_as_f32(sin),
        read_as_f32(pos),
        read_as_f32(q_norm),
        read_as_f32(k_norm),
        has_qk_norm,
        read_as_f32(sinks) if has_sinks else List[Float32](),
        num_rows,
        s_max,
        num_heads,
        num_kv_heads,
        head_dim,
        SCALE,
        EPS,
        sliding_window,
    )

    var num_tiles = num_rows * num_kv_heads
    comptime if num_splits == 1:
        comptime kernel = attention[
            num_heads,
            num_kv_heads,
            head_dim,
            has_qk_norm,
            has_sinks,
            sliding_window,
            window,
            tokens_at_once,
        ]
        ctx.enqueue_function[kernel](
            qkv,
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            q_norm,
            k_norm,
            sinks,
            dst,
            Int64(s_max),
            Int64(0),
            grid_dim=num_tiles,
            block_dim=THREADS_PER_CTA,
            shared_mem_bytes=32768,
        )
    else:
        comptime group = num_heads // num_kv_heads
        var partial = ctx.enqueue_create_buffer[.float32](
            num_tiles * num_splits * group * (head_dim + 4)
        )
        comptime split = attention_split[
            num_heads,
            num_kv_heads,
            head_dim,
            has_qk_norm,
            has_sinks,
            sliding_window,
            window,
            tokens_at_once,
            num_splits,
        ]
        ctx.enqueue_function[split](
            qkv,
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            q_norm,
            k_norm,
            sinks,
            partial,
            Int64(s_max),
            Int64(0),
            grid_dim=num_tiles * num_splits,
            block_dim=THREADS_PER_CTA,
            shared_mem_bytes=32768,
        )
        comptime merge = attention_merge[num_heads, num_kv_heads, head_dim, num_splits]
        ctx.enqueue_function[merge](
            partial,
            dst,
            Int64(0),
            grid_dim=num_tiles,
            block_dim=THREADS_PER_CTA,
            shared_mem_bytes=32768,
        )
    ctx.synchronize()

    var cache_rows = [r for r in range(num_rows * s_max)]
    assert_rows_close(
        "attention",
        read_as_f32(dst),
        expected,
        num_heads * head_dim,
        [r for r in range(num_rows)],
        4e-2,
    )
    var got_k_cache = read_as_f32(k_cache)
    var got_v_cache = read_as_f32(v_cache)
    assert_rows_close("K cache", got_k_cache, expected_k_cache, kv_stride, cache_rows, 4e-2)
    assert_rows_close("V cache", got_v_cache, expected_v_cache, kv_stride, cache_rows, 0.0)
    print("ok attention", num_heads, num_kv_heads, head_dim, "splits", num_splits, "rows", num_rows)


def check_argmax(ctx: DeviceContext, cols: Int) raises:
    comptime NUM_ROWS = 2
    var logits = random_buffer(ctx, NUM_ROWS * cols, 4.0)
    var dst = ctx.enqueue_create_buffer[.int32](NUM_ROWS)
    ctx.enqueue_function[argmax](
        logits,
        dst,
        Int64(cols),
        Int64(0),
        grid_dim=NUM_ROWS,
        block_dim=THREADS_PER_CTA,
        shared_mem_bytes=1024,
    )
    ctx.synchronize()
    assert_equal(read_as_f32(dst), reference_argmax_rows(read_as_f32(logits), NUM_ROWS, cols))
    print("ok argmax", cols)


def check_top_k_softmax[cols: Int, k: Int](ctx: DeviceContext) raises:
    # More rows than warps, so that some warps have two.
    comptime NUM_ROWS = NUM_WARPS + 3
    var logits = random_buffer(ctx, NUM_ROWS * cols, 4.0)
    with logits.map_to_host() as host:
        # Equal elements, the largest of their row, in different lanes and in the same one.
        for c in [3, 5, cols - 5]:
            host[cols + c] = 5.0
    var probs = ctx.enqueue_create_buffer[.float32](NUM_ROWS * k)
    var indices = ctx.enqueue_create_buffer[.int32](NUM_ROWS * k)
    comptime kernel = top_k_softmax[cols, k, NUM_ROWS]
    ctx.enqueue_function[kernel](logits, probs, indices, grid_dim=1, block_dim=THREADS_PER_CTA)
    ctx.synchronize()
    var x = read_as_f32(logits)
    assert_equal(read_as_f32(indices), reference_top_k_indices(x, NUM_ROWS, cols, k))
    var rows = [r for r in range(NUM_ROWS)]
    var expected = reference_top_k_probs(x, NUM_ROWS, cols, k)
    assert_rows_close("top_k_softmax", read_as_f32(probs), expected, k, rows, 1e-5)
    print("ok top_k_softmax", cols, "k", k)


def check_argmax_split[num_splits: Int](ctx: DeviceContext, cols: Int) raises:
    comptime NUM_ROWS = 2
    var logits = random_buffer(ctx, NUM_ROWS * cols, 4.0)
    var pvals = ctx.enqueue_create_buffer[.float32](NUM_ROWS * num_splits)
    var pidxs = ctx.enqueue_create_buffer[.int32](NUM_ROWS * num_splits)
    var dst = ctx.enqueue_create_buffer[.int32](NUM_ROWS)
    comptime split_k = argmax_split[num_splits]
    comptime merge_k = argmax_merge[num_splits]
    ctx.enqueue_function[split_k](
        logits,
        pvals,
        pidxs,
        Int64(cols),
        Int64(0),
        grid_dim=NUM_ROWS * num_splits,
        block_dim=THREADS_PER_CTA,
        shared_mem_bytes=1024,
    )
    ctx.enqueue_function[merge_k](
        pvals,
        pidxs,
        dst,
        grid_dim=NUM_ROWS,
        block_dim=THREADS_PER_CTA,
    )
    ctx.synchronize()
    assert_equal(read_as_f32(dst), reference_argmax_rows(read_as_f32(logits), NUM_ROWS, cols))
    print("ok argmax_split", cols, "splits", num_splits)


def check_gather(ctx: DeviceContext) raises:
    comptime COLS = 2048
    var table = random_buffer(ctx, 50 * COLS, 1.0)
    var indices = int_buffer(ctx, [49, 0, 17])
    var dst = ctx.enqueue_create_buffer[BF16](3 * COLS)
    ctx.enqueue_function[gather](
        table, indices, dst, Int64(COLS), grid_dim=3, block_dim=THREADS_PER_CTA
    )
    ctx.synchronize()
    var expected = reference_gather_rows(read_as_f32(table), read_as_f32(indices), 3, COLS)
    assert_equal(read_as_f32(dst), expected)
    print("ok gather")


@inline(.always)
def square[W: Int](x: SIMD[.float32, W]) -> SIMD[.float32, W]:
    return x * x


def few_row_products[
    rows: Int, cols: Int, num_steps: Int
](lhs: BF16Ptr, rhs: BF16Ptr, dst: F32Ptr, zero: Int64):
    """Computes two products, with `rhs` and with the columns after it, and the sums of squares
    of the rows of `lhs`. Megakernels let TMA fill the pages, here the threads do."""
    comptime Sums = FewRowSums[rows, cols, FEW_ROW_STEPS, 2]
    comptime K = num_steps * FEW_ROW_STEPS
    var tid = thread_idx.x
    var smem = shared_memory(zero)
    var warp_sums = smem.unsafe_offset(Sums.stored_floats)
    var tiles = warp_sums.unsafe_offset(4 * rows).unsafe_bitcast[Scalar[BF16]]()
    var page = tiles.unsafe_offset(rows * K)
    for i in range(tid, rows * K, THREADS_PER_CTA):
        var tile = i // (rows * FEW_ROW_STEPS)
        var row = i // FEW_ROW_STEPS % rows
        tiles[unsafe_offset=i] = lhs[
            unsafe_offset=row * K + tile * FEW_ROW_STEPS + i % FEW_ROW_STEPS
        ]
    barrier()
    var consumer = tid < 128
    var sums = Sums(tid % 128)
    comptime for i in range(2):
        for step in range(num_steps):
            for at in range(tid, FEW_ROW_STEPS * cols, THREADS_PER_CTA):
                var k = step * FEW_ROW_STEPS + at // cols
                page[unsafe_offset=at] = rhs[unsafe_offset=k * 2 * cols + i * cols + at % cols]
            barrier()
            if consumer:
                sums.add_page[i=i](tiles.unsafe_offset(step * rows * FEW_ROW_STEPS), page)
            barrier()
    if consumer:
        sums.store(smem)
        comptime for row in range(rows):
            var part = few_row_sum[square, rows, FEW_ROW_STEPS, num_steps](tiles, row, tid)
            if tid % 32 == 0:
                warp_sums[unsafe_offset=row * 4 + tid // 32] = part
    barrier()
    for idx in range(tid, 2 * rows * cols // SUM_COLUMNS, THREADS_PER_CTA):
        var vec = idx % (cols // SUM_COLUMNS)
        var row = idx // (cols // SUM_COLUMNS)
        var total: SIMD[.float32, SUM_COLUMNS]
        if row < rows:
            total = Sums.total[0](smem, row, vec)
        else:
            total = Sums.total[1](smem, row - rows, vec)
        store_aligned[SUM_COLUMNS](dst, idx * SUM_COLUMNS, total)
    if tid < rows:
        dst[unsafe_offset=2 * rows * cols + tid] = load_aligned[4](warp_sums, tid * 4).reduce_add()


def check_few_rows[rows: Int, cols: Int, num_steps: Int](ctx: DeviceContext) raises:
    comptime K = num_steps * FEW_ROW_STEPS
    var lhs = random_buffer(ctx, rows * K, 1.0)
    var rhs = random_buffer(ctx, K * 2 * cols, 1.0)
    var dst = ctx.enqueue_create_buffer[.float32](2 * rows * cols + rows)
    ctx.enqueue_function[few_row_products[rows, cols, num_steps]](
        lhs, rhs, dst, Int64(0), grid_dim=1, block_dim=THREADS_PER_CTA, shared_mem_bytes=32768
    )
    ctx.synchronize()
    var a = read_as_f32(lhs)
    var b = read_as_f32(rhs)
    var expected = List[Float32](length=2 * rows * cols + rows, fill=0)
    for row in range(rows):
        for k in range(K):
            var x = a[row * K + k]
            for i in range(2):
                for n in range(cols):
                    expected[(i * rows + row) * cols + n] += x * b[k * 2 * cols + i * cols + n]
            expected[2 * rows * cols + row] += x * x
    var result = read_as_f32(dst)
    for i in range(len(expected)):
        if abs(result[i] - expected[i]) > 1e-3 * max(Float32(1.0), abs(expected[i])):
            raise Error(t"few rows: element {i} is {result[i]}, expected {expected[i]}")
    print("ok few rows", rows, cols, num_steps)


def random_buffer(ctx: DeviceContext, len: Int, limit: Float64) raises -> DeviceBuffer[BF16]:
    """Uniformly distributed between `-limit` and `limit`."""
    var buf = ctx.enqueue_create_buffer[BF16](len)
    with buf.map_to_host() as host:
        for i in range(len):
            host[i] = random_float64(-limit, limit).cast[BF16]()
    return buf^


def int_buffer(ctx: DeviceContext, values: List[Int32]) raises -> DeviceBuffer[.int32]:
    var buf = ctx.enqueue_create_buffer[.int32](len(values))
    with buf.map_to_host() as host:
        for i in range(len(values)):
            host[i] = values[i]
    return buf^


def main() raises:
    comptime if not has_accelerator():
        print("no GPU")
        return
    seed(1)
    var ctx = DeviceContext()
    # No cached token, fewer than warps, and many with a last step that is not full.
    check_attention[16, 8, 128, True](ctx, 64, [0])
    check_attention[16, 8, 128, True](ctx, 700, [1, 9, 699])
    # Four query heads per KV head. Positions on both sides of a full round of windows.
    check_attention[32, 8, 128, True](ctx, 300, [128, 129])
    # Two elements per lane, no QK-norm.
    check_attention[4, 2, 64, False](ctx, 300, [7, 255])
    # Wide windows: 8 tokens for Hopper and 16 for Blackwell, and one with a token for every lane.
    check_attention[4, 2, 64, False, window=8](ctx, 300, [1, 64, 255])
    check_attention[4, 2, 64, True, window=16](ctx, 300, [1, 129, 255])
    check_attention[4, 2, 64, False, window=16, num_splits=4](ctx, 700, [5, 699])
    check_attention[4, 2, 64, False, window=32](ctx, 300, [7, 299])
    # Groups of 3, as in Llama-3.2-3B: neither offsets nor partial results are powers of two.
    check_attention[24, 8, 128, False](ctx, 300, [128, 255])
    check_attention[24, 8, 128, False, num_splits=4](ctx, 700, [5, 699])
    # Split-KV: slices that are empty, shorter than the others, all full, and > NUM_WARPS splits.
    check_attention[16, 8, 128, True, num_splits=4](ctx, 700, [0, 5, 256, 699])
    check_attention[16, 8, 128, True, num_splits=16](ctx, 700, [0, 128, 699])
    # On both sides of the first token that leaves the window, and with less than one per part.
    check_attention[8, 2, 64, False, window=4, has_sinks=True, sliding_window=128](
        ctx, 300, [0, 127, 128, 299]
    )
    check_attention[8, 2, 64, False, window=4, num_splits=2, has_sinks=True, sliding_window=128](
        ctx, 300, [0, 1, 128, 299]
    )
    # A window multiplied in parts, which swaps levels of the sum over the lanes and replaces each
    # token as soon as it is used: two parts, as many as tokens, and with the last window half empty.
    check_attention[8, 2, 64, False, window=4, tokens_at_once=2](ctx, 300, [0, 31, 64, 299])
    check_attention[4, 2, 64, True, window=16, tokens_at_once=4](ctx, 300, [1, 129, 255])
    check_attention[4, 2, 64, False, window=4, num_splits=4, tokens_at_once=1](ctx, 700, [5, 699])
    # Groups of 8, as in GPT-OSS. Not a wider window, for the reason that `WIDE_HEAD_WINDOW` gives:
    # results on an M4 Max are then wrong with and without sinks.
    check_attention[16, 2, 64, False, window=1, has_sinks=True](ctx, 300, [0, 127, 299])
    # Sinks between the gains of the norms and the result, without a window.
    check_attention[4, 2, 64, True, window=8, has_sinks=True](ctx, 300, [0, 299])
    # One vector, which a single lane reads. Less than a step of all warps. Qwen3's vocabulary.
    for cols in [8, 8000, 151936]:
        check_argmax(ctx, cols)
    # Split-Argmax: empty slices (64 cols / 16 splits) and Qwen3's full vocabulary (64 splits).
    check_argmax_split[16](ctx, 64)
    check_argmax_split[64](ctx, 151936)
    # A value per lane, and several with lanes that have fewer.
    check_top_k_softmax[32, 4](ctx)
    check_top_k_softmax[72, 7](ctx)
    check_gather(ctx)
    # Every thread busy, and columns that leave threads idle, with few and with many rows. An
    # M4 has 32 KB of shared memory, which 8 rows would exceed.
    check_few_rows[1, 16, 3](ctx)
    check_few_rows[4, 48, 2](ctx)
    check_few_rows[6, 24, 2](ctx)
