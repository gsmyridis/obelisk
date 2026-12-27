"""Decode attention: one new token per row attends to the cached tokens before it.

A Task computes the query heads that share one KV head, for one row (sequence) of the batch.
It normalises (QK-norm, optional) and rotates (RoPE) the queries and the new key, appends the new
K and V to the KV cache at position `pos[r]`, and attends to tokens `0` to `pos[r]`.

**Work split.** A warp holds each vector of `head_dim` elements spread over its lanes, `E =
head_dim / 32` consecutive elements per lane, so loading one row of K or V is one coalesced
access and a dot product is one `warp.sum`. Cached tokens are dealt out to warps in turn. Each
warp keeps its own softmax over its tokens (`_RunningSoftmax`), and because two of those can be
merged into one, no warp needs the scores of another.

**Whole or split.** `decode_attention` does all of this in one Task. With few rows there are fewer
such Tasks than SMs, so Split-KV cuts the cached tokens into `num_splits` slices as well: each
`decode_attention_split` Task attends to one slice and writes its softmax to HBM, and a
`decode_attention_merge` Task merges them once an Event says that all slices are done.

A `_RunningSoftmax` takes `head_dim + 4` floats per query head (two metadata floats plus two
padding floats so the weighted sum starts on a 16-byte boundary for vector loads and stores).
In memory it is kept in

    smem     [num_warps, group, head_dim + 4]                    one CTA, warps -> head warps
    partial  [num_tiles * num_splits, group, head_dim + 4]       HBM, slices -> merge

where `group = num_heads / num_kv_heads` is the number of query heads per KV head.
"""

from std.math import exp2, max as math_max, rsqrt
from std.utils.static_tuple import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from ..scalar import round_to
from .aligned import load_aligned, store_aligned

comptime _LOG2_E = Float32(1.4426950408889634)
"""Turns a power of e into a power of two: the GPU has an instruction for `exp2` only."""


# =======================================================================
# Public kernels
# =======================================================================


@inline(.always)
def decode_attention[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    num_warps: Int,
    first_warp: Int,
    tokens_per_step: Int,
](
    qkv: MutPointer[Scalar[dtype], _],
    k_cache: MutPointer[Scalar[dtype], _],
    v_cache: MutPointer[Scalar[dtype], _],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    pos: MutPointer[Int32, _],
    q_norm: MutPointer[Scalar[dtype], _],
    k_norm: MutPointer[Scalar[dtype], _],
    dst: MutPointer[Scalar[dtype], _],
    smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
    row_start: Int,
    row_end: Int,
    s_max: Int,
    h_kv: Int,
    scale: Float32,
    eps: Float32,
    tid: Int,
):
    """Attention of the query heads of KV head `h_kv`, for rows `row_start..row_end`.

    Every thread of the CTA calls this, and it ends with a `barrier()`.

    Parameters:
        dtype: The dtype of the tensors in HBM.
        num_heads: Query heads.
        num_kv_heads: KV heads. Must divide `num_heads`.
        head_dim: Elements per head: 32 times a power of two.
        has_qk_norm: Whether queries and keys go through RMSNorm. If not, `q_norm`, `k_norm`
            and `eps` are not used.
        num_warps: How many warps compute.
        first_warp: The first of them.
        tokens_per_step: Cached tokens a warp loads before it uses the first, which hides the
            latency of HBM.

    Args:
        qkv: `[rows, (num_heads + 2 * num_kv_heads) * head_dim]`: all queries of a row, then
            its keys, then its values.
        k_cache: `[rows, s_max, num_kv_heads, head_dim]`, of rotated keys.
        v_cache: Like `k_cache`, of values.
        cos: The RoPE table `[s_max, head_dim / 2]`.
        sin: Like `cos`.
        pos: The position of each row's new token, less than `s_max`.
        q_norm: The RMSNorm weight of the queries, `[head_dim]`.
        k_norm: The RMSNorm weight of the keys, `[head_dim]`.
        dst: The result, `[rows, num_heads, head_dim]`.
        smem: Room for `num_warps * group * (head_dim + 4)` floats.
        row_start: The first row of this Task.
        row_end: The end of its rows, exclusive.
        s_max: How many tokens the cache holds per row.
        h_kv: The KV head of this Task.
        scale: Multiplies the scores, usually `1 / sqrt(head_dim)`.
        eps: Added to the mean square in RMSNorm.
        tid: The index of the calling thread in the CTA.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime State = _RunningSoftmax[E, group]

    var scale_log2 = scale * _LOG2_E
    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps
    for r in range(row_start, row_end):
        if active:
            var p = Int(pos[unsafe_offset=r])
            var row = qkv.unsafe_offset(r * qkv_stride + lane * E)
            var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E
            var q = _load_queries[E, group, has_qk_norm](row, h_kv, q_norm, cos, sin, p, lane, eps)
            var state = State()
            if w == 0:
                _add_new_token[num_heads, num_kv_heads, has_qk_norm](
                    state,
                    q,
                    row,
                    k_cache,
                    v_cache,
                    cache_at,
                    k_norm,
                    cos,
                    sin,
                    h_kv,
                    p,
                    lane,
                    eps,
                    scale_log2,
                )
            _add_cached_tokens[kv_stride, num_warps, tokens_per_step](
                state, q, k_cache, v_cache, cache_at, w, p, scale_log2
            )
            comptime for g in range(group):
                state.store_head[g](smem.unsafe_offset((w * group + g) * State.num_floats), lane)
        barrier()
        if active:
            comptime for g in range(group):
                if w == g % num_warps:
                    var merged = State.merge_head[num_warps](smem, 0, g, lane)
                    _store_result[num_heads, head_dim](dst, r, h_kv * group + g, lane, merged)
        barrier()


@inline(.always)
def decode_attention_split[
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
    qkv: MutPointer[Scalar[dtype], _],
    k_cache: MutPointer[Scalar[dtype], _],
    v_cache: MutPointer[Scalar[dtype], _],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    pos: MutPointer[Int32, _],
    q_norm: MutPointer[Scalar[dtype], _],
    k_norm: MutPointer[Scalar[dtype], _],
    partial: MutPointer[Float32, _],
    smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
    r: Int,
    s_max: Int,
    h_kv: Int,
    tile_idx: Int,
    split_idx: Int,
    scale: Float32,
    eps: Float32,
    tid: Int,
):
    """The first phase of Split-KV: attends to slice `split_idx` of the cached tokens and writes
    the softmax of each query head to `partial`. Slice 0 also handles the new token.

    Every thread of the CTA calls this, and it ends with a `barrier()`. What is not listed here
    is as in `decode_attention`.

    Parameters:
        num_splits: How many slices the cached tokens of a row are cut into.

    Args:
        partial: The result: `[num_tiles * num_splits, group, head_dim + 4]` floats.
        r: The row of this Task.
        tile_idx: The number of the pair `(r, h_kv)`, which places the result in `partial`.
        split_idx: The slice of this Task.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime State = _RunningSoftmax[E, group]

    var scale_log2 = scale * _LOG2_E
    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps
    if active:
        var p = Int(pos[unsafe_offset=r])
        var row = qkv.unsafe_offset(r * qkv_stride + lane * E)
        var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E
        var q = _load_queries[E, group, has_qk_norm](row, h_kv, q_norm, cos, sin, p, lane, eps)
        var state = State()
        if split_idx == 0 and w == 0:
            _add_new_token[num_heads, num_kv_heads, has_qk_norm](
                state,
                q,
                row,
                k_cache,
                v_cache,
                cache_at,
                k_norm,
                cos,
                sin,
                h_kv,
                p,
                lane,
                eps,
                scale_log2,
            )
        var slice_len = (p + num_splits - 1) // num_splits
        var start = split_idx * slice_len
        var end = min(start + slice_len, p)
        _add_cached_tokens[kv_stride, num_warps, tokens_per_step](
            state, q, k_cache, v_cache, cache_at, start + w, end, scale_log2
        )
        comptime for g in range(group):
            state.store_head[g](smem.unsafe_offset((w * group + g) * State.num_floats), lane)
    barrier()
    if active:
        comptime for g in range(group):
            if w == g % num_warps:
                var merged = State.merge_head[num_warps](smem, 0, g, lane)
                var at = (tile_idx * num_splits + split_idx) * group + g
                merged.store_head[0](partial.unsafe_offset(at * State.num_floats), lane)
    barrier()


@inline(.always)
def decode_attention_merge[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    num_warps: Int,
    first_warp: Int,
    num_splits: Int,
](
    partial: MutPointer[Float32, _],
    dst: MutPointer[Scalar[dtype], _],
    smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
    r: Int,
    h_kv: Int,
    tile_idx: Int,
    tid: Int,
):
    """The second phase of Split-KV: merges the softmaxes of all slices into the result.

    Call it once every slice of `tile_idx` is in `partial`. Every thread of the CTA calls this,
    and it ends with a `barrier()`. What is not listed here is as in `decode_attention`.

    Parameters:
        num_warps: How many warps compute.
        first_warp: The first of them.
        num_splits: How many slices the cached tokens of a row are cut into.

    Args:
        partial: What `decode_attention_split` wrote.
        smem: Room for `num_warps * group * (head_dim + 4)` floats.
        r: The row of this Task.
        tile_idx: The number of the pair `(r, h_kv)`.
    """
    comptime group = num_heads // num_kv_heads
    comptime State = _RunningSoftmax[head_dim // WARP_SIZE, group]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps
    if active:
        comptime for g in range(group):
            if w == g % num_warps:
                var merged = State.merge_head[num_splits](partial, tile_idx * num_splits, g, lane)
                _store_result[num_heads, head_dim](dst, r, h_kv * group + g, lane, merged)
    barrier()


# =======================================================================
# Softmax state
# =======================================================================


struct _RunningSoftmax[E: Int, num_heads: Int](TrivialRegisterPassable):
    """The softmax of `num_heads` query heads over the tokens seen so far, spread over a warp.

    With `s` the score of a token in powers of two and `V` its value, each head has

        peak         = max(s)
        total        = sum(exp2(s - peak))
        weighted_sum = sum(exp2(s - peak) * V)      this lane's `E` elements of it

    so the result is `weighted_sum / total`. Scaling by the peak keeps every `exp2` at most 1.
    A head without tokens has a peak so low that its weight in a merge is zero.

    In memory a head takes `num_floats` floats: `peak`, `total`, two padding floats (for 16-byte
    vector alignment), then the `weighted_sum` of all lanes. The heads of one state follow each
    other.
    """

    comptime HEADER_FLOATS = 4
    comptime num_floats = Self.E * WARP_SIZE + Self.HEADER_FLOATS
    """The size of one head in memory."""

    var peak: StaticTuple[Float32, Self.num_heads]
    var total: StaticTuple[Float32, Self.num_heads]
    var weighted_sum: StaticTuple[SIMD[.float32, Self.E], Self.num_heads]

    @inline(.always)
    def __init__(out self):
        """The softmax over no tokens."""
        self.peak = {fill = Float32(-1e30)}
        self.total = {fill = Float32(0.0)}
        self.weighted_sum = {fill = SIMD[.float32, Self.E](0.0)}

    @inline(.always)
    def add_token(
        mut self,
        q: StaticTuple[SIMD[.float32, Self.E], Self.num_heads],
        k: SIMD[.float32, Self.E],
        v: SIMD[.float32, Self.E],
        scale_log2: Float32,
    ):
        """Adds the token with key `k` and value `v`, which all heads share. `scale_log2` is the
        scale of the scores times `log2(e)`."""
        comptime for g in range(Self.num_heads):
            var score = warp.sum((q[g] * k).reduce_add()) * scale_log2
            var new_peak = math_max(self.peak[g], score)
            var decay = exp2(self.peak[g] - new_peak)
            var weight = exp2(score - new_peak)
            self.total[g] = self.total[g] * decay + weight
            self.weighted_sum[g] = self.weighted_sum[g] * decay + v * weight
            self.peak[g] = new_peak

    @inline(.always)
    def store_head[g: Int](self, dst: MutPointer[Float32, _, address_space=_], lane: Int):
        """Writes head `g` to memory. All lanes of the warp call this."""
        if lane == 0:
            dst[unsafe_offset=0] = self.peak[g]
            dst[unsafe_offset=1] = self.total[g]
        store_aligned[Self.E](dst, Self.HEADER_FLOATS + lane * Self.E, self.weighted_sum[g])

    @staticmethod
    @inline(.always)
    def merge_head[
        count: Int
    ](
        states: MutPointer[Float32, _, address_space=_], first: Int, g: Int, lane: Int
    ) -> _RunningSoftmax[Self.E, 1]:
        """The softmax of head `g` over the tokens of `count` states in memory, from state
        `first` on. Fully unrolled and branchless so HBM loads pipeline across splits."""
        var merged = _RunningSoftmax[Self.E, 1]()
        comptime for i in range(count):
            var head = states.unsafe_offset(((first + i) * Self.num_heads + g) * Self.num_floats)
            merged.peak[0] = math_max(merged.peak[0], head[unsafe_offset=0])
        comptime for i in range(count):
            var head = states.unsafe_offset(((first + i) * Self.num_heads + g) * Self.num_floats)
            var weight = exp2(head[unsafe_offset=0] - merged.peak[0])
            merged.total[0] += head[unsafe_offset=1] * weight
            var vec = load_aligned[Self.E](head, Self.HEADER_FLOATS + lane * Self.E)
            merged.weighted_sum[0] += vec * weight
        return merged


# =======================================================================
# Steps of a Task
#
# Each is called by the lanes of one warp. `row` and `cache_at` already include the lane's own
# offset into a vector: `row` points into the QKV row, `cache_at` is the element of token 0.
# =======================================================================


@inline(.always)
def _load_queries[
    dtype: DType, //, E: Int, group: Int, has_qk_norm: Bool
](
    row: MutPointer[Scalar[dtype], _],
    h_kv: Int,
    q_norm: MutPointer[Scalar[dtype], _],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    p: Int,
    lane: Int,
    eps: Float32,
) -> StaticTuple[SIMD[.float32, E], group]:
    """Loads, normalizes and rotates every query head of KV head `h_kv` directly in registers."""
    comptime head_dim = E * WARP_SIZE
    var q = StaticTuple[SIMD[.float32, E], group](fill=SIMD[.float32, E](0.0))
    comptime for g in range(group):
        q[g] = _load_rotated[E, has_qk_norm](
            row, (h_kv * group + g) * head_dim, q_norm, cos, sin, p, lane, eps
        )
    return q


@inline(.always)
def _add_new_token[
    dtype: DType, E: Int, group: Int, //, num_heads: Int, num_kv_heads: Int, has_qk_norm: Bool
](
    mut state: _RunningSoftmax[E, group],
    q: StaticTuple[SIMD[.float32, E], group],
    row: MutPointer[Scalar[dtype], _],
    k_cache: MutPointer[Scalar[dtype], _],
    v_cache: MutPointer[Scalar[dtype], _],
    cache_at: Int,
    k_norm: MutPointer[Scalar[dtype], _],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    h_kv: Int,
    p: Int,
    lane: Int,
    eps: Float32,
    scale_log2: Float32,
):
    """Appends the K and V of the new token to the cache at position `p`, and attends to it.

    One warp of one Task does this. The others stop before `p`, so nobody reads the cache
    entry while it is written: this warp uses K and V from its registers.
    """
    comptime head_dim = E * WARP_SIZE
    comptime kv_stride = num_kv_heads * head_dim
    var k = _load_rotated[E, has_qk_norm](
        row, (num_heads + h_kv) * head_dim, k_norm, cos, sin, p, lane, eps
    )
    var v = load_aligned[E](row, (num_heads + num_kv_heads + h_kv) * head_dim)
    store_aligned[E](k_cache, cache_at + p * kv_stride, k.cast[dtype]())
    store_aligned[E](v_cache, cache_at + p * kv_stride, v)
    state.add_token(q, k, v.cast[.float32](), scale_log2)


@inline(.always)
def _add_cached_tokens[
    dtype: DType, E: Int, group: Int, //, kv_stride: Int, num_warps: Int, tokens_per_step: Int
](
    mut state: _RunningSoftmax[E, group],
    q: StaticTuple[SIMD[.float32, E], group],
    k_cache: MutPointer[Scalar[dtype], _],
    v_cache: MutPointer[Scalar[dtype], _],
    cache_at: Int,
    first: Int,
    end: Int,
    scale_log2: Float32,
):
    """Attends to every `num_warps`-th token of `first..end`, which are this warp's share."""
    comptime Vec = SIMD[dtype, E]
    var t = first
    while t < end:
        # All loads of a step start before the first result is needed.
        var ks = StaticTuple[Vec, tokens_per_step](fill=Vec(0.0))
        var vs = StaticTuple[Vec, tokens_per_step](fill=Vec(0.0))
        comptime for u in range(tokens_per_step):
            var at = t + u * num_warps
            if at < end:
                ks[u] = load_aligned[E](k_cache, cache_at + at * kv_stride)
                vs[u] = load_aligned[E](v_cache, cache_at + at * kv_stride)
        comptime for u in range(tokens_per_step):
            if t + u * num_warps < end:
                state.add_token(q, ks[u].cast[.float32](), vs[u].cast[.float32](), scale_log2)
        t += tokens_per_step * num_warps


@inline(.always)
def _load_rotated[
    dtype: DType, //, E: Int, has_qk_norm: Bool
](
    row: MutPointer[Scalar[dtype], _],
    at: Int,
    norm_weight: MutPointer[Scalar[dtype], _],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    position: Int,
    lane: Int,
    eps: Float32,
) -> SIMD[.float32, E]:
    """This lane's elements of the query or key at `row[at]`, normalised (QK-norm, if the model
    has it) and rotated to `position`."""
    var x = load_aligned[E](row, at).cast[.float32]()
    comptime if has_qk_norm:
        x = _warp_rms_norm(x, norm_weight, lane, eps)
    return _warp_rope[dtype](x, cos, sin, position, lane)


@inline(.always)
def _warp_rms_norm[
    dtype: DType, E: Int, //
](x: SIMD[.float32, E], weight: MutPointer[Scalar[dtype], _], lane: Int, eps: Float32) -> SIMD[
    .float32, E
]:
    """RMSNorm of a vector that a warp holds, `E` consecutive elements per lane."""
    var sq = warp.sum((x * x).reduce_add())
    var inv_rms = rsqrt(sq / Float32(E * WARP_SIZE) + eps)
    var w = load_aligned[E](weight, lane * E).cast[.float32]()
    return round_to[dtype](x * inv_rms) * w


@inline(.always)
def _warp_rope[
    E: Int, //, dtype: DType
](
    x: SIMD[.float32, E],
    cos: MutPointer[Float32, _],
    sin: MutPointer[Float32, _],
    table_row: Int,
    lane: Int,
) -> SIMD[.float32, E]:
    """Rotates a vector that a warp holds, `E` consecutive elements per lane, and rounds the
    result to `dtype`.

    Element `d` of the first half pairs with `d + head_dim / 2`, which is 16 lanes away.
    """
    comptime half_lanes = WARP_SIZE // 2
    var other = SIMD[.float32, E](0.0)
    comptime for i in range(E):
        other[i] = warp.shuffle_xor(x[i], UInt32(half_lanes))
    var at = table_row * half_lanes * E + (lane % half_lanes) * E
    var c = load_aligned[E](cos, at)
    var s = load_aligned[E](sin, at)
    if lane < half_lanes:
        s = -s
    return round_to[dtype](x * c + other * s)


@inline(.always)
def _store_result[
    dtype: DType, E: Int, //, num_heads: Int, head_dim: Int
](dst: MutPointer[Scalar[dtype], _], r: Int, head: Int, lane: Int, softmax: _RunningSoftmax[E, 1],):
    """Writes this lane's elements of the attention of query head `head` in row `r`."""
    var at = r * num_heads * head_dim + head * head_dim + lane * E
    store_aligned[E](dst, at, (softmax.weighted_sum[0] / softmax.total[0]).cast[dtype]())
