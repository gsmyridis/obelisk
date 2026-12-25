"""Checks the attention, argmax and gather kernels on this machine's GPU against the CPU
reference. They use no Hopper instruction, so any GPU with 32-wide warps will do.

`test_qwen3_mojo.py` runs this file.
"""
from std.sys import has_accelerator
from std.random import random_float64, seed
from max.gpu import thread_idx, block_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.memory import AddressSpace, external_memory
from obelisk_rt.hopper import gpu_argmax_rows, gpu_decode_attn, gpu_gather_rows
from obelisk_rt.host import read_as_f32
from obelisk_rt.testing import (
    assert_rows_close,
    fill_rope_tables,
    reference_argmax_rows,
    reference_decode_attn,
    reference_gather_rows,
)

comptime BF = DType.bfloat16
comptime Ptr = MutPointer[Scalar[BF], MutAnyOrigin]
comptime F32 = MutPointer[Float32, MutAnyOrigin]
comptime I32 = MutPointer[Int32, MutAnyOrigin]

# `zero` is 0. Without it the offsets into shared memory are compile-time constants, which
# crash Mojo's Metal backend.


def attn[
    HQ: Int, HKV: Int, HD: Int, NORM: Bool
](
    qkv: Ptr,
    kc: Ptr,
    vc: Ptr,
    cos: F32,
    sin: F32,
    pos: I32,
    qn: Ptr,
    kn: Ptr,
    dst: Ptr,
    rows: Int64,
    s_max: Int64,
    zero: Int64,
):
    var smem = external_memory[
        Float32, address_space=AddressSpace.shared, alignment=128
    ]().unsafe_offset(Int(zero))
    var task = Int(block_idx.x)
    var row = task // HKV
    gpu_decode_attn[BF, HQ, HKV, HD, NORM, 8, 4, 8](
        qkv,
        kc,
        vc,
        cos,
        sin,
        pos,
        qn,
        kn,
        dst,
        smem,
        row,
        row + 1,
        Int(s_max),
        task % HKV,
        Float32(0.0883883),
        Float32(1e-6),
        Int(thread_idx.x),
    )


def argmax(logits: Ptr, dst: I32, cols: Int64, zero: Int64):
    var smem = external_memory[
        Float32, address_space=AddressSpace.shared, alignment=128
    ]().unsafe_offset(Int(zero))
    var r = Int(block_idx.x)
    gpu_argmax_rows[BF, 8, 8, 4, 4](
        logits,
        dst,
        smem,
        smem.unsafe_offset(64).unsafe_bitcast[Int32](),
        r,
        r + 1,
        Int(cols),
        Int(thread_idx.x),
    )


def gather(table: Ptr, idx: I32, dst: Ptr, cols: Int64):
    var r = Int(block_idx.x)
    gpu_gather_rows[BF, DType.int32, 8, 8, 4](
        table, idx, dst, r, r + 1, Int(cols), Int(thread_idx.x)
    )


def rnd(ctx: DeviceContext, n: Int, scale: Float64) raises -> DeviceBuffer[BF]:
    var b = ctx.enqueue_create_buffer[BF](n)
    with b.map_to_host() as h:
        for i in range(n):
            h[i] = random_float64(-scale, scale).cast[BF]()
    return b^


def check_attn[
    HQ: Int, HKV: Int, HD: Int, NORM: Bool
](ctx: DeviceContext, B: Int, S: Int, positions: List[Int]) raises:
    var QKV = (HQ + 2 * HKV) * HD
    var KV = HKV * HD
    var qkv = rnd(ctx, B * QKV, 1.0)
    var kc = rnd(ctx, B * S * KV, 1.0)
    var vc = rnd(ctx, B * S * KV, 1.0)
    var qn = rnd(ctx, HD, 1.5)
    var kn = rnd(ctx, HD, 1.5)
    var cos = ctx.enqueue_create_buffer[DType.float32](S * HD // 2)
    var sin = ctx.enqueue_create_buffer[DType.float32](S * HD // 2)
    fill_rope_tables(cos, sin, S, HD // 2)
    var pos = ctx.enqueue_create_buffer[DType.int32](B)
    with pos.map_to_host() as h:
        for i in range(B):
            h[i] = Int32(positions[i])
    var dst = ctx.enqueue_create_buffer[BF](B * HQ * HD)
    dst.enqueue_fill(0.0)
    var k0 = read_as_f32(kc)
    var v0 = read_as_f32(vc)
    comptime kernel = attn[HQ, HKV, HD, NORM]
    ctx.enqueue_function[kernel](
        qkv.unsafe_ptr(),
        kc.unsafe_ptr(),
        vc.unsafe_ptr(),
        cos.unsafe_ptr(),
        sin.unsafe_ptr(),
        pos.unsafe_ptr(),
        qn.unsafe_ptr(),
        kn.unsafe_ptr(),
        dst.unsafe_ptr(),
        Int64(B),
        Int64(S),
        Int64(0),
        grid_dim=B * HKV,
        block_dim=384,
        shared_mem_bytes=32768,
    )
    ctx.synchronize()
    var want = reference_decode_attn[BF](
        read_as_f32(qkv),
        k0,
        v0,
        read_as_f32(cos),
        read_as_f32(sin),
        read_as_f32(pos),
        read_as_f32(qn),
        read_as_f32(kn),
        NORM,
        B,
        S,
        HQ,
        HKV,
        HD,
        Float32(0.0883883),
        Float32(1e-6),
    )
    var rows = List[Int]()
    for i in range(B):
        rows.append(i)
    assert_rows_close("attention", read_as_f32(dst), want, HQ * HD, rows, 4e-2)
    var crows = List[Int]()
    for i in range(B * S):
        crows.append(i)
    assert_rows_close("k_cache", read_as_f32(kc), k0, KV, crows, 4e-2)
    assert_rows_close("v_cache", read_as_f32(vc), v0, KV, crows, 0.0)
    print("ok attention", HQ, HKV, HD, NORM, "B", B, "S", S)


def main() raises:
    comptime if not has_accelerator():
        print("no GPU")
        return
    seed(1)
    var ctx = DeviceContext()
    check_attn[16, 8, 128, True](ctx, 1, 64, [0])
    check_attn[16, 8, 128, True](ctx, 3, 700, [1, 9, 699])
    check_attn[32, 8, 128, True](ctx, 2, 300, [128, 129])
    check_attn[4, 2, 64, False](ctx, 2, 300, [7, 255])
    for cols in [8, 1000 * 8, 151936]:
        var B = 2
        var logits = rnd(ctx, B * cols, 4.0)
        var idx = ctx.enqueue_create_buffer[DType.int32](B)
        ctx.enqueue_function[argmax](
            logits.unsafe_ptr(),
            idx.unsafe_ptr(),
            Int64(cols),
            Int64(0),
            grid_dim=B,
            block_dim=384,
            shared_mem_bytes=1024,
        )
        ctx.synchronize()
        var want = reference_argmax_rows(read_as_f32(logits), B, cols)
        var got = read_as_f32(idx)
        for r in range(B):
            if got[r] != want[r]:
                raise Error(
                    "argmax " + String(got[r]) + " != " + String(want[r])
                )
        print("ok argmax", cols)
    var table = rnd(ctx, 50 * 2048, 1.0)
    var ids = ctx.enqueue_create_buffer[DType.int32](3)
    with ids.map_to_host() as h:
        h[0] = 49
        h[1] = 0
        h[2] = 17
    var out = ctx.enqueue_create_buffer[BF](3 * 2048)
    ctx.enqueue_function[gather](
        table.unsafe_ptr(),
        ids.unsafe_ptr(),
        out.unsafe_ptr(),
        Int64(2048),
        grid_dim=3,
        block_dim=384,
        shared_mem_bytes=1024,
    )
    ctx.synchronize()
    assert_rows_close(
        "gather",
        read_as_f32(out),
        reference_gather_rows(read_as_f32(table), read_as_f32(ids), 3, 2048),
        2048,
        [0, 1, 2],
        0.0,
    )
    print("ok gather")
