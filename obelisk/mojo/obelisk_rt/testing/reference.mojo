"""CPU references, which share no tiling with the kernels, and how to compare with them."""

from std.math import cos, exp, isfinite, max as math_max, rsqrt, sin, sqrt
from max.gpu.host import DeviceBuffer

from ..scalar import round_to


def fill_rope_tables(
    cos_table: DeviceBuffer[DType.float32],
    sin_table: DeviceBuffer[DType.float32],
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


def sample_rows(num_rows: Int, max_samples: Int) -> List[Int]:
    """Evenly spaced row indices that always include the first and last row."""
    var rows = List[Int]()
    if num_rows <= max_samples:
        for i in range(num_rows):
            rows.append(i)
        return rows^
    for i in range(max_samples):
        rows.append(i * (num_rows - 1) // (max_samples - 1))
    return rows^


def reference_matmul_row(
    a: List[Float32], b: List[Float32], k: Int, n: Int, row: Int
) -> List[Float32]:
    """Row `row` of `a @ b`, summed in f32 with a plain loop."""
    var out = List[Float32](length=n, fill=0.0)
    for kk in range(k):
        var av = a[row * k + kk]
        for j in range(n):
            out[j] += av * b[kk * n + j]
    return out^


def reference_gather_rows(
    table: List[Float32], indices: List[Float32], num_rows: Int, cols: Int
) -> List[Float32]:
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
    num_rows: Int,
    s_max: Int,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    scale: Float32,
    eps: Float32,
) -> List[Float32]:
    var half = head_dim // 2
    var group = num_heads // num_kv_heads
    var qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    var kv_stride = num_kv_heads * head_dim
    var out_stride = num_heads * head_dim
    var out = List[Float32](length=num_rows * out_stride, fill=0.0)

    for r in range(num_rows):
        var p = Int(pos[r])
        var cache_base = r * s_max
        for h_kv in range(num_kv_heads):
            var k_vec = List[Float32](length=head_dim, fill=0.0)
            for d in range(head_dim):
                k_vec[d] = qkv[r * qkv_stride + (num_heads + h_kv) * head_dim + d]
            if has_qk_norm:
                var sq = Float32(0.0)
                for d in range(head_dim):
                    sq += k_vec[d] * k_vec[d]
                var inv_rms = rsqrt(sq / Float32(head_dim) + eps)
                for d in range(head_dim):
                    k_vec[d] = round_to[dtype, 1](k_vec[d] * inv_rms) * k_norm[d]
            var k_rot = List[Float32](length=head_dim, fill=0.0)
            for d in range(half):
                var c = cos[p * half + d]
                var s = sin[p * half + d]
                k_rot[d] = round_to[dtype, 1](k_vec[d] * c - k_vec[d + half] * s)
                k_rot[d + half] = round_to[dtype, 1](k_vec[d + half] * c + k_vec[d] * s)
            for d in range(head_dim):
                var idx = (cache_base + p) * kv_stride + h_kv * head_dim + d
                k_cache[idx] = k_rot[d]
                v_cache[idx] = qkv[r * qkv_stride + (num_heads + num_kv_heads + h_kv) * head_dim + d]

            for g in range(group):
                var h_q = h_kv * group + g
                var q_vec = List[Float32](length=head_dim, fill=0.0)
                for d in range(head_dim):
                    q_vec[d] = qkv[r * qkv_stride + h_q * head_dim + d]
                if has_qk_norm:
                    var sq = Float32(0.0)
                    for d in range(head_dim):
                        sq += q_vec[d] * q_vec[d]
                    var inv_rms = rsqrt(sq / Float32(head_dim) + eps)
                    for d in range(head_dim):
                        q_vec[d] = round_to[dtype, 1](q_vec[d] * inv_rms) * q_norm[d]
                var q_rot = List[Float32](length=head_dim, fill=0.0)
                for d in range(half):
                    var c = cos[p * half + d]
                    var s = sin[p * half + d]
                    q_rot[d] = round_to[dtype, 1](q_vec[d] * c - q_vec[d + half] * s)
                    q_rot[d + half] = round_to[dtype, 1](q_vec[d + half] * c + q_vec[d] * s)

                var m_val = Float32(-1e30)
                var l_val = Float32(0.0)
                var o_vec = List[Float32](length=head_dim, fill=0.0)
                for t in range(p + 1):
                    var dot = Float32(0.0)
                    for d in range(head_dim):
                        dot += q_rot[d] * k_cache[(cache_base + t) * kv_stride + h_kv * head_dim + d]
                    var score = dot * scale
                    var m_new = math_max(m_val, score)
                    var alpha = exp(m_val - m_new)
                    var prob = exp(score - m_new)
                    l_val = l_val * alpha + prob
                    for d in range(head_dim):
                        var vt = v_cache[(cache_base + t) * kv_stride + h_kv * head_dim + d]
                        o_vec[d] = o_vec[d] * alpha + prob * vt
                    m_val = m_new
                for d in range(head_dim):
                    out[r * out_stride + h_q * head_dim + d] = round_to[dtype, 1](o_vec[d] / l_val)
    return out^


def reference_argmax_rows(
    logits: List[Float32], num_rows: Int, cols: Int
) -> List[Float32]:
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


def assert_rows_close(
    what: String, got: List[Float32], expected: List[Float32], n: Int, rows: List[Int], tol: Float32
) raises:
    """Fails on the first non-finite or out-of-tolerance element of the listed rows.

    The tolerance scales with the row's RMS: dot products cancel, so a purely
    relative bound would reject correct results near zero.
    """
    for r in rows:
        var sq = Float32(0.0)
        for j in range(n):
            sq += expected[r * n + j] * expected[r * n + j]
        var bound = tol * sqrt(sq / Float32(n)) + Float32(1e-6)
        for j in range(n):
            var g = got[r * n + j]
            var e = expected[r * n + j]
            # Written so that NaN fails: every comparison with NaN is false.
            if not (isfinite(g) and abs(g - e) <= bound):
                raise Error(
                    what + " mismatch at [" + String(r) + ", " + String(j) + "]: got "
                    + String(g) + ", expected " + String(e)
                )
