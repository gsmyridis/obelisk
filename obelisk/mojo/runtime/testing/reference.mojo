"""The kernels as plain loops on the CPU.

They share no tiling with the kernels, so a mistake in a tile, a slice or a warp's share cannot
be in both. They round to the kernel's dtype where the kernel does (`round_to`), which keeps the
tolerance of a comparison small. All tensors are lists of `Float32`, integers included.
"""

from std.memory import bitcast
from std.math import cos, exp, max as math_max, rsqrt, sin
from max.gpu.host import DeviceBuffer

from ..scalar import round_to


def fill_rope_tables(
    cos_table: DeviceBuffer[.float32],
    sin_table: DeviceBuffer[.float32],
    positions: Int,
    half_dim: Int,
) raises:
    """Fills `[positions, half_dim]` RoPE tables with base 1e6."""
    with cos_table.map_to_host() as c, sin_table.map_to_host() as s:
        for p in range(positions):
            for i in range(half_dim):
                var angle = Float64(p) / 1e6 ** (Float64(i) / Float64(half_dim))
                c[p * half_dim + i] = Float32(cos(angle))
                s[p * half_dim + i] = Float32(sin(angle))


def reference_matmul_row(
    a: List[Float32], b: List[Float32], k: Int, n: Int, row: Int, first_row: Int = 0
) -> List[Float32]:
    """Row `row` of `a @ b`, summed in f32 with a plain loop. The right operand starts at row
    `first_row` of `b`, which may be a stack of matrices."""
    var out = List[Float32](length=n, fill=0.0)
    for kk in range(k):
        var av = a[row * k + kk]
        for j in range(n):
            out[j] += av * b[(first_row + kk) * n + j]
    return out^


def reference_mxfp4_row(
    a: List[Float32], b: List[Float32], k: Int, n: Int, row: Int, first_row: Int = 0
) -> List[Float32]:
    """As `reference_matmul_row`, for a right operand of 4-bit elements. `b` has the 32-bit words
    in which they are stored, as the bits of its elements."""
    var magnitudes: List[Float32] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    # Where a word has the bits of each of its 8 codes, lowest first.
    # fmt: off
    var places: List = [
        6, 7, 8, 15, 22, 23, 24, 31, 10, 11, 12, 19, 26, 27, 28, 3,
        16, 17, 18, 25, 0, 1, 2, 9, 4, 5, 30, 13, 20, 21, 14, 29,
    ]
    # fmt: on
    var out = List[Float32](length=n, fill=0.0)
    for kk in range(k):
        # 128 steps take 16 words of codes and one of scales.
        var group = first_row + kk // 128 * 17
        var step = kk % 128
        for j in range(n):
            var codes = bitcast[.uint32](b[(group + step // 8) * n + j])
            var code = 0
            for bit in range(4):
                code |= (Int(codes >> UInt32(places[step % 8 * 4 + bit])) & 1) << bit
            var scales = bitcast[.uint32](b[(group + 16) * n + j])
            var scale = Int(scales >> UInt32(step // 32 * 8)) & 255
            var value = magnitudes[code % 8] * Float32(2.0) ** (scale - 127)
            out[j] += a[row * k + kk] * (-value if code >= 8 else value)
    return out^


def reference_gather_rows(
    table: List[Float32], indices: List[Float32], num_rows: Int, cols: Int
) -> List[Float32]:
    """Row `indices[r]` of `table`, for each `r`."""
    var out = List[Float32](length=num_rows * cols, fill=0.0)
    for r in range(num_rows):
        var src = Int(indices[r])
        for c in range(cols):
            out[r * cols + c] = table[src * cols + c]
    return out^


def reference_decode_attn[
    dtype: DType
](
    qkv: List[Float32],
    mut k_cache: List[Float32],
    mut v_cache: List[Float32],
    cos: List[Float32],
    sin: List[Float32],
    pos: List[Float32],
    q_norm: List[Float32],
    k_norm: List[Float32],
    has_qk_norm: Bool,
    sinks: List[Float32],
    num_rows: Int,
    s_max: Int,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    scale: Float32,
    eps: Float32,
    sliding_window: Int,
) -> List[Float32]:
    """One decoding step of attention: `[num_rows, num_heads, head_dim]`.

    Like the kernels, it appends the new token at position `pos[r]` to the caches and attends
    to tokens `0` to `pos[r]`, or to the last `sliding_window` of them if that is not 0. The
    arguments have the shapes that `decode_attention` documents. Without sinks that list is empty.
    """
    var group = num_heads // num_kv_heads
    var qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    var kv_stride = num_kv_heads * head_dim
    var out = List[Float32](capacity=num_rows * num_heads * head_dim)

    for r in range(num_rows):
        var p = Int(pos[r])
        var row = r * qkv_stride
        for h_kv in range(num_kv_heads):
            # Token `t` of this KV head is at `cache + t * kv_stride`.
            var cache = r * s_max * kv_stride + h_kv * head_dim
            var k = _slice(qkv, row + (num_heads + h_kv) * head_dim, head_dim)
            if has_qk_norm:
                k = _rms_norm[dtype](k, k_norm, eps)
            k = _rope[dtype](k, cos, sin, p)
            var v = _slice(qkv, row + (num_heads + num_kv_heads + h_kv) * head_dim, head_dim)
            for d in range(head_dim):
                k_cache[cache + p * kv_stride + d] = k[d]
                v_cache[cache + p * kv_stride + d] = v[d]

            for h in range(h_kv * group, (h_kv + 1) * group):
                var q = _slice(qkv, row + h * head_dim, head_dim)
                if has_qk_norm:
                    q = _rms_norm[dtype](q, q_norm, eps)
                q = _rope[dtype](q, cos, sin, p)

                var peak = Float32(-1e30)
                var total = Float32(0.0)
                if len(sinks) > 0:
                    peak = sinks[h]
                    total = 1.0
                var weighted_sum = List[Float32](length=head_dim, fill=0.0)
                for t in range(p + 1):
                    if sliding_window > 0 and p - t >= sliding_window:
                        continue
                    var at = cache + t * kv_stride
                    var dot = Float32(0.0)
                    for d in range(head_dim):
                        dot += q[d] * k_cache[at + d]
                    var score = dot * scale
                    var new_peak = math_max(peak, score)
                    var decay = exp(peak - new_peak)
                    var weight = exp(score - new_peak)
                    total = total * decay + weight
                    for d in range(head_dim):
                        weighted_sum[d] = weighted_sum[d] * decay + weight * v_cache[at + d]
                    peak = new_peak
                # Query heads come in order, so the result can be appended.
                for d in range(head_dim):
                    out.append(round_to[dtype, 1](weighted_sum[d] / total))
    return out^


def _slice(x: List[Float32], start: Int, len: Int) -> List[Float32]:
    return [x[start + d] for d in range(len)]


def _rms_norm[dtype: DType](x: List[Float32], weight: List[Float32], eps: Float32) -> List[Float32]:
    var sq = Float32(0.0)
    for value in x:
        sq += value * value
    var inv_rms = rsqrt(sq / Float32(len(x)) + eps)
    return [round_to[dtype, 1](x[d] * inv_rms) * weight[d] for d in range(len(x))]


def _rope[
    dtype: DType
](x: List[Float32], cos: List[Float32], sin: List[Float32], position: Int) -> List[Float32]:
    """Rotates each pair `(x[d], x[d + half])` by the angle in row `position` of the tables."""
    var half = len(x) // 2
    var out = List[Float32](length=len(x), fill=0.0)
    for d in range(half):
        var c = cos[position * half + d]
        var s = sin[position * half + d]
        out[d] = round_to[dtype, 1](x[d] * c - x[d + half] * s)
        out[d + half] = round_to[dtype, 1](x[d + half] * c + x[d] * s)
    return out^


def reference_argmax_rows(logits: List[Float32], num_rows: Int, cols: Int) -> List[Float32]:
    """The column of the largest element of each row, the first one if there are several."""
    var out = List[Float32](length=num_rows, fill=0.0)
    for r in range(num_rows):
        var best_val = Float32(-1e30)
        var best_idx = 0
        for c in range(cols):
            var v = logits[r * cols + c]
            if v > best_val:
                best_val = v
                best_idx = c
        out[r] = Float32(best_idx)
    return out^


def reference_top_k_indices(
    logits: List[Float32], num_rows: Int, cols: Int, k: Int
) -> List[Float32]:
    """The columns of the `k` largest elements of each row, the largest first and of equal ones the
    first."""
    var out = List[Float32](capacity=num_rows * k)
    for r in range(num_rows):
        var is_taken = List[Bool](length=cols, fill=False)
        for _ in range(k):
            var best = -1
            for c in range(cols):
                if is_taken[c]:
                    continue
                if best < 0 or logits[r * cols + c] > logits[r * cols + best]:
                    best = c
            is_taken[best] = True
            out.append(Float32(best))
    return out^


def reference_top_k_probs(logits: List[Float32], num_rows: Int, cols: Int, k: Int) -> List[Float32]:
    """The softmax over the elements that `reference_top_k_indices` finds."""
    var indices = reference_top_k_indices(logits, num_rows, cols, k)
    var out = List[Float32](capacity=num_rows * k)
    for r in range(num_rows):
        var peak = logits[r * cols + Int(indices[r * k])]
        var weights = [exp(logits[r * cols + Int(indices[r * k + i])] - peak) for i in range(k)]
        var total = Float32(0.0)
        for weight in weights:
            total += weight
        for weight in weights:
            out.append(weight / total)
    return out^
