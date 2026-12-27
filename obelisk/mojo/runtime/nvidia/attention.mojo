"""Decode attention: one new token per row attends to the cached tokens before it.

A Task computes the query heads that share one KV head, for one row (sequence) of the batch.
It normalises (QK-norm, optional) and rotates (RoPE) the queries and the new key, appends the new
K and V to the KV cache at position `pos[r]`, and attends to tokens `0` to `pos[r]`.

**Work split.** A warp holds each vector of `head_dim` elements spread over its lanes, `E =
head_dim / 32` consecutive elements per lane, so loading one row of K or V is one coalesced
access. Cached tokens are dealt out to warps in turn. Each warp keeps its own softmax over its
tokens (`_RunningSoftmax`), and because two of those can be merged into one, no warp needs the
scores of another.

**Several tokens at once.** A dot product needs a sum over the lanes, and the softmax a peak. One
token at a time, every instruction would wait for the one before it, and a warp would mostly be
idle. So a warp works on a *window* of tokens (`_TokenWindow`): it computes all their dot products
together (`_sum_over_lanes`) and updates the softmax once. The instructions for different tokens do
not depend on each other, and there are fewer of them.

**Loads come first.** Cached tokens were written when earlier tokens were decoded, so they do not
depend on the Tasks that compute the queries. A kernel loads its first window *before* it calls
`wait_for_input`, and then the latency of memory passes while it waits for the queries.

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

from std.bit import log2_floor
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

comptime _NO_PEAK = Float32(-1e30)
"""The peak of a softmax over no tokens: far below every score."""

comptime _NO_TOKEN = Float32(-2e30)
"""The score of a token that does not exist. It is far below `_NO_PEAK` too, so that its weight is
zero even if the whole window is empty."""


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
    window: Int,
    Wait: def() -> None,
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
    wait_for_input: Wait,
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
        window: Cached tokens that a warp loads and processes at once: a power of two up to 32.
            More hide more of the latency of HBM and take more registers.
        Wait: The type of `wait_for_input`.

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
        wait_for_input: Returns once `qkv` is there. Every thread calls it, once per row. Nothing
            else that the kernel reads may depend on Tasks of the same launch.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime State = _RunningSoftmax[E, group]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps

    for r in range(row_start, row_end):
        _attend_to_slice[num_heads, num_kv_heads, head_dim, has_qk_norm, num_warps, window, 1](
            qkv,
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            q_norm,
            k_norm,
            smem,
            r,
            s_max,
            h_kv,
            0,
            scale,
            eps,
            w,
            lane,
            wait_for_input,
        )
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
    window: Int,
    num_splits: Int,
    Wait: def() -> None,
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
    wait_for_input: Wait,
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
    comptime State = _RunningSoftmax[E, group]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps
    _attend_to_slice[num_heads, num_kv_heads, head_dim, has_qk_norm, num_warps, window, num_splits](
        qkv,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        q_norm,
        k_norm,
        smem,
        r,
        s_max,
        h_kv,
        split_idx,
        scale,
        eps,
        w,
        lane,
        wait_for_input,
    )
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
        self.peak = {fill = _NO_PEAK}
        self.total = {fill = Float32(0.0)}
        self.weighted_sum = {fill = SIMD[.float32, Self.E](0.0)}

    @inline(.always)
    def add_tokens[
        dtype: DType, window: Int, //
    ](
        mut self,
        scores: StaticTuple[Float32, Self.num_heads],
        values: StaticTuple[SIMD[dtype, Self.E], window],
    ):
        """Adds `window` tokens at once, whose `values` all heads share.

        Args:
            scores: The scores of token `lane % window` for each head, in powers of two. A token
                with `_NO_TOKEN` as its score adds nothing.
            values: This lane's elements of the value of every token.
        """
        var weights = scores
        comptime for g in range(Self.num_heads):
            var new_peak = math_max(self.peak[g], _max_over_window[window](scores[g]))
            var decay = exp2(self.peak[g] - new_peak)
            weights[g] = exp2(scores[g] - new_peak)
            self.peak[g] = new_peak
            self.total[g] = self.total[g] * decay
            self.weighted_sum[g] = self.weighted_sum[g] * decay
        comptime for u in range(window):
            var value = values[u].cast[.float32]()
            comptime for g in range(Self.num_heads):
                var weight = warp.shuffle_idx(weights[g], UInt32(u))
                self.total[g] += weight
                self.weighted_sum[g] = value.fma(weight, self.weighted_sum[g])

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
def _attend_to_slice[
    dtype: DType,
    Wait: def() -> None,
    //,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    num_warps: Int,
    window: Int,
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
    smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
    r: Int,
    s_max: Int,
    h_kv: Int,
    split_idx: Int,
    scale: Float32,
    eps: Float32,
    w: Int,
    lane: Int,
    wait_for_input: Wait,
):
    """Leaves in `smem` the softmax of each of the `num_warps` warps over its tokens of slice
    `split_idx`. The new token belongs to warp 0 of slice 0.

    Every thread of the CTA calls this, and it ends with a `barrier()`. Those whose `w` is not in
    `0..num_warps` only wait.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime State = _RunningSoftmax[E, group]

    var active = w >= 0 and w < num_warps
    var p = Int(pos[unsafe_offset=r])
    var slice_len = (p + num_splits - 1) // num_splits
    var start = split_idx * slice_len
    var end = min(start + slice_len, p)
    var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E
    # A warp that does not compute has a window behind the last token, and loads nothing.
    var tokens = _TokenWindow[dtype, E, window](start + w if active else end, end)
    tokens.load_keys[kv_stride, num_warps](k_cache, cache_at)
    tokens.load_values[kv_stride, num_warps](v_cache, cache_at)
    wait_for_input()

    if active:
        var scale_log2 = scale * _LOG2_E
        var row = qkv.unsafe_offset(r * qkv_stride + lane * E)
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
        while tokens.first < end:
            # The keys of the next window are loaded into the registers of this one as soon as the
            # scores no longer need them, and likewise the values. So loads are on their way
            # during most of the arithmetic, without registers for a second window.
            var products = _dot_products(q, tokens.keys)
            var penalty = Float32(0.0) if tokens.contains[num_warps](lane % window) else _NO_TOKEN
            var values = tokens.values
            tokens.first += window * num_warps
            tokens.load_keys[kv_stride, num_warps](k_cache, cache_at)
            var scores = StaticTuple[Float32, group](fill=_NO_TOKEN)
            comptime for g in range(group):
                scores[g] = _sum_over_lanes(products[g], lane) * scale_log2 + penalty
            state.add_tokens(scores, values)
            tokens.load_values[kv_stride, num_warps](v_cache, cache_at)
        comptime for g in range(group):
            state.store_head[g](smem.unsafe_offset((w * group + g) * State.num_floats), lane)
    barrier()


struct _TokenWindow[dtype: DType, E: Int, size: Int](TrivialRegisterPassable):
    """The cached tokens that a warp works on at once: `size` of them, `num_warps` apart from
    `first` on. Those from `end` on do not exist. Their keys and values are zero."""

    comptime Vec = SIMD[Self.dtype, Self.E]

    var first: Int
    var end: Int
    var keys: StaticTuple[Self.Vec, Self.size]
    """This lane's elements of each key."""
    var values: StaticTuple[Self.Vec, Self.size]
    """This lane's elements of each value."""

    @inline(.always)
    def __init__(out self, first: Int, end: Int):
        """A window whose keys and values are not loaded yet."""
        comptime assert Self.size.is_power_of_two() and Self.size <= WARP_SIZE
        self.first = first
        self.end = end
        self.keys = {fill = Self.Vec(0.0)}
        self.values = {fill = Self.Vec(0.0)}

    @inline(.always)
    def contains[num_warps: Int](self, u: Int) -> Bool:
        """Whether token `u` of the window exists."""
        return self.first + u * num_warps < self.end

    @inline(.always)
    def load_keys[
        stride: Int, num_warps: Int
    ](mut self, cache: MutPointer[Scalar[Self.dtype], _], cache_at: Int):
        """Starts to load the keys. The first use of one waits for it."""
        self.keys = self._load[stride, num_warps](cache, cache_at)

    @inline(.always)
    def load_values[
        stride: Int, num_warps: Int
    ](mut self, cache: MutPointer[Scalar[Self.dtype], _], cache_at: Int):
        """Starts to load the values."""
        self.values = self._load[stride, num_warps](cache, cache_at)

    @inline(.always)
    def _load[
        stride: Int, num_warps: Int
    ](self, cache: MutPointer[Scalar[Self.dtype], _], cache_at: Int) -> StaticTuple[
        Self.Vec, Self.size
    ]:
        var loaded = StaticTuple[Self.Vec, Self.size](fill=Self.Vec(0.0))
        comptime for u in range(Self.size):
            if self.contains[num_warps](u):
                var at = self.first + u * num_warps
                loaded[u] = load_aligned[Self.E](cache, cache_at + at * stride)
        return loaded


@inline(.always)
def _dot_products[
    dtype: DType, E: Int, group: Int, window: Int, //
](
    q: StaticTuple[SIMD[.float32, E], group], keys: StaticTuple[SIMD[dtype, E], window]
) -> StaticTuple[StaticTuple[Float32, window], group]:
    """This lane's part of the dot product of every query with every key."""
    var parts = StaticTuple[StaticTuple[Float32, window], group](
        fill=StaticTuple[Float32, window](fill=Float32(0.0))
    )
    comptime for u in range(window):
        var k = keys[u].cast[.float32]()
        comptime for g in range(group):
            var part = q[g][0] * k[0]
            comptime for i in range(1, E):
                part = q[g][i].fma(k[i], part)
            parts[g][u] = part
    return parts


@inline(.always)
def _sum_over_lanes[count: Int, //](parts: StaticTuple[Float32, count], lane: Int) -> Float32:
    """Sums each of `count` numbers over the warp. A lane gets sum `lane % count`.

    `warp.sum` would take 5 shuffles for each. Here two lanes that exchange numbers also divide
    the work: one goes on with the first half of the sums and the other with the second. That takes
    `count - 1` shuffles until each lane has one sum left, and then one for every level of the tree
    that remains. For 4 sums, of which lane 0 gets the first:

        lane    0        1        2        3
        parts   0 1 2 3  0 1 2 3  0 1 2 3  0 1 2 3
                0 1      0 1      2 3      2 3          exchanged with lane ^ 2
                0        1        2        3            exchanged with lane ^ 1

    Parameters:
        count: A power of two up to 32.
    """
    comptime levels = log2_floor(count)
    var sums = parts
    comptime for level in range(levels):
        comptime half = count >> (level + 1)
        var has_second_half = (lane & half) != 0
        comptime for i in range(half):
            var kept = sums[i + half] if has_second_half else sums[i]
            var given = sums[i] if has_second_half else sums[i + half]
            sums[i] = kept + warp.shuffle_xor(given, UInt32(half))
    var sum = sums[0]
    comptime for level in range(levels, log2_floor(WARP_SIZE)):
        sum += warp.shuffle_xor(sum, UInt32(1 << level))
    return sum


@inline(.always)
def _max_over_window[window: Int](value: Float32) -> Float32:
    """The largest `value` of the lanes `0..window`, if lane `l` has the same one as lane
    `l % window`."""
    var largest = value
    comptime for level in range(log2_floor(window)):
        largest = math_max(largest, warp.shuffle_xor(largest, UInt32(1 << level)))
    return largest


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
    var products = _dot_products(q, StaticTuple[_, 1](k))
    var scores = StaticTuple[Float32, group](fill=_NO_TOKEN)
    comptime for g in range(group):
        scores[g] = _sum_over_lanes(products[g], lane) * scale_log2
    state.add_tokens(scores, StaticTuple[_, 1](v))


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
