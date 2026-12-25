"""Kernels that are not a GEMM: gather, grouped-query decode attention, argmax.

Every thread of the CTA calls these, but only `num_warps` warps from `first_warp` on compute:
the warps before them have given most of their registers away. Nothing here moves data
between warps except through shared memory, with a `barrier()` between write and read.
"""

from std.math import exp2, max as math_max, rsqrt
from std.sys import size_of
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from ..scalar import round_to

comptime LOG2E = Float32(1.4426950408889634)


@always_inline
def gpu_gather_rows[
    dtype: DType, idx_dtype: DType, width: Int, num_warps: Int, first_warp: Int
](
    table: MutPointer[Scalar[dtype], MutAnyOrigin],
    indices: MutPointer[Scalar[idx_dtype], MutAnyOrigin],
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    row_start: Int,
    row_end: Int,
    cols: Int,
    tid: Int,
):
    """Copies `table[indices[r], :]` to `dst[r, :]`, `width` elements at a time.

    `width` must divide `cols`.
    """
    var worker = tid - first_warp * WARP_SIZE
    if worker >= 0 and worker < num_warps * WARP_SIZE:
        for r in range(row_start, row_end):
            var src = Int(indices[unsafe_offset=r]) * cols
            var c = worker * width
            while c < cols:
                var v = table.unsafe_load[width=width, alignment=width * size_of[dtype]()](src + c)
                dst.unsafe_store[width=width, alignment=width * size_of[dtype]()](r * cols + c, v)
                c += num_warps * WARP_SIZE * width
    barrier()


@always_inline
def warp_rms_norm[
    dtype: DType, E: Int
](
    x: SIMD[DType.float32, E],
    weight: MutPointer[Scalar[dtype], MutAnyOrigin],
    lane: Int,
    eps: Float32,
) -> SIMD[DType.float32, E]:
    """RMSNorm of a vector that a warp holds, `E` consecutive elements per lane."""
    var sq = warp.sum((x * x).reduce_add())
    var inv_rms = rsqrt(sq / Float32(E * WARP_SIZE) + eps)
    var w = weight.unsafe_load[width=E, alignment=E * size_of[dtype]()](lane * E).cast[DType.float32]()
    return round_to[dtype, E](x * inv_rms) * w


@always_inline
def warp_rope[
    dtype: DType, E: Int
](
    x: SIMD[DType.float32, E],
    cos: MutPointer[Float32, MutAnyOrigin],
    sin: MutPointer[Float32, MutAnyOrigin],
    table_row: Int,
    lane: Int,
) -> SIMD[DType.float32, E]:
    """Rotates a vector that a warp holds, `E` consecutive elements per lane.

    Element `d` of the first half pairs with `d + head_dim / 2`, which is 16 lanes away.
    """
    comptime half_lanes = WARP_SIZE // 2
    var other = SIMD[DType.float32, E](0.0)
    comptime for i in range(E):
        other[i] = warp.shuffle_xor(x[i], UInt32(half_lanes))
    var at = table_row * half_lanes * E + (lane % half_lanes) * E
    var c = cos.unsafe_load[width=E, alignment=E * 4](at)
    var s = sin.unsafe_load[width=E, alignment=E * 4](at)
    if lane < half_lanes:
        s = -s
    return round_to[dtype, E](x * c + other * s)


@always_inline
def attend_token[
    E: Int, group: Int
](
    q: StaticTuple[SIMD[DType.float32, E], group],
    k: SIMD[DType.float32, E],
    v: SIMD[DType.float32, E],
    scale_log2: Float32,
    mut peak: StaticTuple[Float32, group],
    mut total: StaticTuple[Float32, group],
    mut out_sum: StaticTuple[SIMD[DType.float32, E], group],
):
    """Adds one token to a warp's running softmax of each query head.

    `out_sum / total` is the result over the tokens so far. Both are relative to `exp2(peak)`,
    where `peak` is scaled by `log2(e)` so `exp2` uses the hardware SFU directly.
    """
    comptime for g in range(group):
        var score = warp.sum((q[g] * k).reduce_add()) * scale_log2
        var new_peak = math_max(peak[g], score)
        var decay = exp2(peak[g] - new_peak)
        var weight = exp2(score - new_peak)
        total[g] = total[g] * decay + weight
        out_sum[g] = out_sum[g] * decay + v * weight
        peak[g] = new_peak


@always_inline
def gpu_decode_attn[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    num_warps: Int,
    first_warp: Int,
    tokens_per_step: Int,
](
    qkv: MutPointer[Scalar[dtype], MutAnyOrigin],
    k_cache: MutPointer[Scalar[dtype], MutAnyOrigin],
    v_cache: MutPointer[Scalar[dtype], MutAnyOrigin],
    cos: MutPointer[Float32, MutAnyOrigin],
    sin: MutPointer[Float32, MutAnyOrigin],
    pos: MutPointer[Int32, MutAnyOrigin],
    q_norm: MutPointer[Scalar[dtype], MutAnyOrigin],
    k_norm: MutPointer[Scalar[dtype], MutAnyOrigin],
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    smem: MutPointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    row_start: Int,
    row_end: Int,
    s_max: Int,
    h_kv: Int,
    scale: Float32,
    eps: Float32,
    tid: Int,
):
    """Decode attention of the query heads that share KV head `h_kv`: optional QK-norm, RoPE,
    KV-cache append at `pos[r]`, and softmax attention over tokens `0..pos[r]`.

    Each cached token goes to one warp, whose lanes hold `head_dim / 32` consecutive elements
    each, so a row of K or V is one coalesced load. `tokens_per_step` tokens are loaded before
    the first is used, which hides the memory latency. Every warp keeps its own running
    softmax; `smem` holds `num_warps * group * (head_dim + 2)` floats to merge them.

    `head_dim / 32` must be a power of two, and `pos[r] < s_max`.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime out_stride = num_heads * head_dim
    comptime slot = head_dim + 2
    comptime Vec = SIMD[DType.float32, E]

    var scale_log2 = scale * LOG2E
    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps

    for r in range(row_start, row_end):
        if active:
            var p = Int(pos[unsafe_offset=r])
            var row = qkv.unsafe_offset(r * qkv_stride + lane * E)

            var q = StaticTuple[Vec, group]()
            comptime for g in range(group):
                var x = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((h_kv * group + g) * head_dim).cast[DType.float32]()
                comptime if has_qk_norm:
                    x = warp_rms_norm[dtype, E](x, q_norm, lane, eps)
                q[g] = warp_rope[dtype, E](x, cos, sin, p, lane)

            var peak = StaticTuple[Float32, group](fill=Float32(-1e30))
            var total = StaticTuple[Float32, group](fill=Float32(0.0))
            var out_sum = StaticTuple[Vec, group](fill=Vec(0.0))

            var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E

            # The new token. Its K and V are used from registers, so no warp has to wait for
            # the cache write.
            if w == 0:
                var k = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((num_heads + h_kv) * head_dim).cast[DType.float32]()
                comptime if has_qk_norm:
                    k = warp_rms_norm[dtype, E](k, k_norm, lane, eps)
                k = warp_rope[dtype, E](k, cos, sin, p, lane)
                var v = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((num_heads + num_kv_heads + h_kv) * head_dim)
                k_cache.unsafe_store[width=E, alignment=E * size_of[dtype]()](cache_at + p * kv_stride, k.cast[dtype]())
                v_cache.unsafe_store[width=E, alignment=E * size_of[dtype]()](cache_at + p * kv_stride, v)
                attend_token[E, group](q, k, v.cast[DType.float32](), scale_log2, peak, total, out_sum)

            # The cached tokens `0..p-1`.
            var t = w
            while t < p:
                var ks = StaticTuple[SIMD[dtype, E], tokens_per_step](fill=SIMD[dtype, E](0.0))
                var vs = StaticTuple[SIMD[dtype, E], tokens_per_step](fill=SIMD[dtype, E](0.0))
                comptime for u in range(tokens_per_step):
                    var at = t + u * num_warps
                    if at < p:
                        ks[u] = k_cache.unsafe_load[width=E, alignment=E * size_of[dtype]()](cache_at + at * kv_stride)
                        vs[u] = v_cache.unsafe_load[width=E, alignment=E * size_of[dtype]()](cache_at + at * kv_stride)
                comptime for u in range(tokens_per_step):
                    if t + u * num_warps < p:
                        attend_token[E, group](
                            q, ks[u].cast[DType.float32](), vs[u].cast[DType.float32](), scale_log2,
                            peak, total, out_sum,
                        )
                t += tokens_per_step * num_warps

            comptime for g in range(group):
                var mine = smem.unsafe_offset((w * group + g) * slot)
                if lane == 0:
                    mine[unsafe_offset=0] = peak[g]
                    mine[unsafe_offset=1] = total[g]
                comptime for i in range(E):
                    mine[unsafe_offset=2 + lane * E + i] = out_sum[g][i]
        barrier()

        if active and w == 0:
            comptime for g in range(group):
                var top = Float32(-1e30)
                comptime for i in range(num_warps):
                    top = math_max(top, smem[unsafe_offset=(i * group + g) * slot])
                var total = Float32(0.0)
                var acc = Vec(0.0)
                comptime for i in range(num_warps):
                    var part = smem.unsafe_offset((i * group + g) * slot)
                    var weight = exp2(part[unsafe_offset=0] - top)
                    total += part[unsafe_offset=1] * weight
                    comptime for e in range(E):
                        acc[e] += part[unsafe_offset=2 + lane * E + e] * weight
                dst.unsafe_store[width=E, alignment=E * size_of[dtype]()](
                    r * out_stride + (h_kv * group + g) * head_dim + lane * E,
                    (acc / total).cast[dtype](),
                )
        barrier()


@always_inline
def gpu_decode_attn_split[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    num_warps: Int,
    first_warp: Int,
    tokens_per_step: Int,
    num_splits: Int,
](
    qkv: MutPointer[Scalar[dtype], MutAnyOrigin],
    k_cache: MutPointer[Scalar[dtype], MutAnyOrigin],
    v_cache: MutPointer[Scalar[dtype], MutAnyOrigin],
    cos: MutPointer[Float32, MutAnyOrigin],
    sin: MutPointer[Float32, MutAnyOrigin],
    pos: MutPointer[Int32, MutAnyOrigin],
    q_norm: MutPointer[Scalar[dtype], MutAnyOrigin],
    k_norm: MutPointer[Scalar[dtype], MutAnyOrigin],
    partial: MutPointer[Float32, MutAnyOrigin],
    smem: MutPointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    r: Int,
    s_max: Int,
    h_kv: Int,
    tile_idx: Int,
    split_idx: Int,
    scale: Float32,
    eps: Float32,
    tid: Int,
):
    """Phase 1 of Split-KV decode attention: computes one slice of cached tokens `0..pos[r]`
    and writes `(peak, total, out_sum)` per query head into `partial`. Split 0 also appends
    the new token's K and V to the KV cache and attends to it."""
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime slot = head_dim + 2
    comptime Vec = SIMD[DType.float32, E]

    var scale_log2 = scale * LOG2E
    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps

    if active:
        var p = Int(pos[unsafe_offset=r])
        var row = qkv.unsafe_offset(r * qkv_stride + lane * E)

        var q = StaticTuple[Vec, group]()
        comptime for g in range(group):
            var x = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((h_kv * group + g) * head_dim).cast[DType.float32]()
            comptime if has_qk_norm:
                x = warp_rms_norm[dtype, E](x, q_norm, lane, eps)
            q[g] = warp_rope[dtype, E](x, cos, sin, p, lane)

        var peak = StaticTuple[Float32, group](fill=Float32(-1e30))
        var total = StaticTuple[Float32, group](fill=Float32(0.0))
        var out_sum = StaticTuple[Vec, group](fill=Vec(0.0))

        var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E

        if split_idx == 0 and w == 0:
            var k = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((num_heads + h_kv) * head_dim).cast[DType.float32]()
            comptime if has_qk_norm:
                k = warp_rms_norm[dtype, E](k, k_norm, lane, eps)
            k = warp_rope[dtype, E](k, cos, sin, p, lane)
            var v = row.unsafe_load[width=E, alignment=E * size_of[dtype]()]((num_heads + num_kv_heads + h_kv) * head_dim)
            k_cache.unsafe_store[width=E, alignment=E * size_of[dtype]()](cache_at + p * kv_stride, k.cast[dtype]())
            v_cache.unsafe_store[width=E, alignment=E * size_of[dtype]()](cache_at + p * kv_stride, v)
            attend_token[E, group](q, k, v.cast[DType.float32](), scale_log2, peak, total, out_sum)

        var chunk = (p + num_splits - 1) // num_splits
        var t_start = split_idx * chunk
        var t_end = min(t_start + chunk, p)
        var t = t_start + w
        while t < t_end:
            var ks = StaticTuple[SIMD[dtype, E], tokens_per_step](fill=SIMD[dtype, E](0.0))
            var vs = StaticTuple[SIMD[dtype, E], tokens_per_step](fill=SIMD[dtype, E](0.0))
            comptime for u in range(tokens_per_step):
                var at = t + u * num_warps
                if at < t_end:
                    ks[u] = k_cache.unsafe_load[width=E, alignment=E * size_of[dtype]()](cache_at + at * kv_stride)
                    vs[u] = v_cache.unsafe_load[width=E, alignment=E * size_of[dtype]()](cache_at + at * kv_stride)
            comptime for u in range(tokens_per_step):
                if t + u * num_warps < t_end:
                    attend_token[E, group](
                        q, ks[u].cast[DType.float32](), vs[u].cast[DType.float32](), scale_log2,
                        peak, total, out_sum,
                    )
            t += tokens_per_step * num_warps

        comptime for g in range(group):
            var mine = smem.unsafe_offset((w * group + g) * slot)
            if lane == 0:
                mine[unsafe_offset=0] = peak[g]
                mine[unsafe_offset=1] = total[g]
            comptime for i in range(E):
                mine[unsafe_offset=2 + lane * E + i] = out_sum[g][i]
    barrier()

    if active and w == 0:
        comptime for g in range(group):
            var top = Float32(-1e30)
            comptime for i in range(num_warps):
                top = math_max(top, smem[unsafe_offset=(i * group + g) * slot])
            var total = Float32(0.0)
            var acc = Vec(0.0)
            comptime for i in range(num_warps):
                var part = smem.unsafe_offset((i * group + g) * slot)
                var weight = exp2(part[unsafe_offset=0] - top)
                total += part[unsafe_offset=1] * weight
                comptime for e in range(E):
                    acc[e] += part[unsafe_offset=2 + lane * E + e] * weight
            var dst_part = partial.unsafe_offset(((tile_idx * num_splits + split_idx) * group + g) * slot)
            if lane == 0:
                dst_part[unsafe_offset=0] = top
                dst_part[unsafe_offset=1] = total
            comptime for e in range(E):
                dst_part[unsafe_offset=2 + lane * E + e] = acc[e]
    barrier()


@always_inline
def gpu_decode_attn_merge[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    first_warp: Int,
    num_splits: Int,
](
    partial: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    r: Int,
    h_kv: Int,
    tile_idx: Int,
    tid: Int,
):
    """Phase 2 of Split-KV decode attention: merges `num_splits` partial softmax states."""
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime out_stride = num_heads * head_dim
    comptime slot = head_dim + 2
    comptime Vec = SIMD[DType.float32, E]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    if w == 0:
        comptime for g in range(group):
            var top = Float32(-1e30)
            comptime for s in range(num_splits):
                var part = partial.unsafe_offset(((tile_idx * num_splits + s) * group + g) * slot)
                top = math_max(top, part[unsafe_offset=0])
            var total = Float32(0.0)
            var acc = Vec(0.0)
            comptime for s in range(num_splits):
                var part = partial.unsafe_offset(((tile_idx * num_splits + s) * group + g) * slot)
                var weight = exp2(part[unsafe_offset=0] - top)
                total += part[unsafe_offset=1] * weight
                comptime for e in range(E):
                    acc[e] += part[unsafe_offset=2 + lane * E + e] * weight
            dst.unsafe_store[width=E, alignment=E * size_of[dtype]()](
                r * out_stride + (h_kv * group + g) * head_dim + lane * E,
                (acc / total).cast[dtype](),
            )
    barrier()


@always_inline
def beats(value: Float32, index: Int32, best: Float32, best_index: Int32) -> Bool:
    """Whether `(value, index)` wins an argmax. Ties go to the lower index."""
    return value > best or (value == best and index < best_index)


@always_inline
def gpu_argmax_rows[
    dtype: DType, width: Int, num_warps: Int, first_warp: Int, vecs_per_step: Int
](
    logits: MutPointer[Scalar[dtype], MutAnyOrigin],
    dst: MutPointer[Int32, MutAnyOrigin],
    smem_val: MutPointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    smem_idx: MutPointer[Int32, MutAnyOrigin, address_space=AddressSpace.shared],
    row_start: Int,
    row_end: Int,
    cols: Int,
    tid: Int,
):
    """Index of the largest element of each row, read `width` elements at a time.

    `width` must divide `cols`. `smem_val` and `smem_idx` hold `num_warps` values each.
    """
    comptime workers = num_warps * WARP_SIZE
    var worker = tid - first_warp * WARP_SIZE
    var active = worker >= 0 and worker < workers
    var lane = tid % WARP_SIZE
    for r in range(row_start, row_end):
        if active:
            var row = logits.unsafe_offset(r * cols)
            var num_vecs = cols // width
            var best = Float32.min
            # Only the best vector is tracked here; its best element is found once at the end.
            var best_vec = 0
            var i = worker
            while i < num_vecs:
                var vecs = StaticTuple[SIMD[dtype, width], vecs_per_step](
                    fill=SIMD[dtype, width](0.0)
                )
                comptime for u in range(vecs_per_step):
                    if i + u * workers < num_vecs:
                        vecs[u] = row.unsafe_load[width=width, alignment=width * size_of[dtype]()]((i + u * workers) * width)
                comptime for u in range(vecs_per_step):
                    if i + u * workers < num_vecs:
                        var top = vecs[u].cast[DType.float32]().reduce_max()
                        if top > best:
                            best = top
                            best_vec = i + u * workers
                i += vecs_per_step * workers

            var at = Int32(best_vec * width)
            var vec = row.unsafe_load[width=width, alignment=width * size_of[dtype]()](best_vec * width).cast[DType.float32]()
            comptime for e in range(width):
                comptime back = width - 1 - e
                if vec[back] == best:
                    at = Int32(best_vec * width + back)
            comptime for bit in range(5):
                var other = warp.shuffle_xor(best, UInt32(1 << bit))
                var other_at = warp.shuffle_xor(at, UInt32(1 << bit))
                if beats(other, other_at, best, at):
                    best = other
                    at = other_at
            if lane == 0:
                smem_val[unsafe_offset=worker // WARP_SIZE] = best
                smem_idx[unsafe_offset=worker // WARP_SIZE] = at
        barrier()
        if worker == 0:
            var best = smem_val[unsafe_offset=0]
            var at = smem_idx[unsafe_offset=0]
            for i in range(1, num_warps):
                var other = smem_val[unsafe_offset=i]
                var other_at = smem_idx[unsafe_offset=i]
                if beats(other, other_at, best, at):
                    best = other
                    at = other_at
            dst[unsafe_offset=r] = at
        barrier()
