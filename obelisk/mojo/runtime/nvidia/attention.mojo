"""Decode attention: one new token per row attends to the cached tokens before it.

A Task computes the query heads that share one KV head, for one row (sequence) of the batch.
It normalises (QK-norm, optional) and rotates (RoPE) the queries and the new key, appends the new
K and V to the KV cache at position `pos[r]`, and attends to tokens `0` to `pos[r]`, or with a sliding
window to the last ones of them.

**Work split.** A warp holds each vector of `head_dim` elements spread over its lanes, `E =
head_dim / 32` consecutive elements per lane, so loading one row of K or V is one coalesced
access. Cached tokens are dealt out to warps in turn. Each warp keeps its own softmax over its
tokens (`_RunningSoftmax`), and because two of those can be merged into one, no warp needs the
scores of another.

**Several tokens at once.** A dot product needs a sum over the lanes, and the softmax a peak. One
token at a time, every instruction would wait for the one before it, and a warp would mostly be
idle. So a warp works on a *window* of tokens (`_TokenWindow`): it computes all their dot products
together (`_exchange_sums`) and updates the softmax once. The instructions for different tokens do
not depend on each other, and there are fewer of them. With many query heads per KV head, a window is
multiplied in parts (`tokens_at_once`), because its products would not fit in the registers.

**Loads come first.** Cached tokens were written when earlier tokens were decoded, so they do not
depend on the Tasks that compute the queries. A kernel loads its first window *before* it calls
`wait_for_input`, and then the latency of memory passes while it waits for the queries.

**Pages for long slices.** Registers hold one window per warp, and so limit how many tokens can be on
their way at once. With `ring_depth > 0`, TMA streams the tokens through a ring of pages in SMEM
(`_CacheRing`) instead, and the loads go on during the arithmetic. This order starts later: the first
page is requested *after* `wait_for_input`. So it pays off for slices with hundreds of tokens.

**Tensor cores.** With 8 query heads per KV head, threads take several times as long to multiply
as TMA to bring the tokens. On Hopper, tensor cores then compute both the scores and the weighted sums
of a page (`CacheProducts`), and the threads only the softmax in between
(`_add_pages_on_tensor_cores`). Its states are merged like those of warps.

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

from std.bit import count_trailing_zeros, log2_floor
from std.math import exp2, max as math_max, rsqrt
from std.utils.static_tuple import StaticTuple
from std.sys import size_of
from layout import Coord, Idx, TileTensor, row_major
from layout.tma_async import SharedMemBarrier, TMATensorTile, create_tensor_tile
from max.gpu import WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia.tma import TensorMapSwizzle, TMADescriptor
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace, fence_async_view_proxy
from max.gpu.sync import barrier, named_barrier, syncwarp

from ..scalar import round_to, widen
from .aligned import load_aligned, store_aligned
from .cache_products import CACHE_ROWS, CacheProducts
from .events import fence_new_mbarriers

comptime WARPS_PER_WG = 4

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
    has_sinks: Bool,
    sliding_window: Int,
    num_warps: Int,
    first_warp: Int,
    window: Int,
    tokens_at_once: Int,
    ring_depth: Int,
    on_tensor_cores: Bool,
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
    sinks: MutPointer[Scalar[dtype], _],
    dst: MutPointer[Scalar[dtype], _],
    cache_descs: MutPointer[TMADescriptor, _],
    mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared],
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
        has_sinks: Whether each softmax has one more score, from `sinks`.
        sliding_window: How many tokens a query attends to at most, the new one included, or 0 if
            to all of them.
        num_warps: How many warps compute.
        first_warp: The first of them.
        window: Cached tokens that a warp loads and processes at once: a power of two up to 32.
            More hide more of the latency of HBM and take more registers.
        tokens_at_once: How many tokens of the window a warp multiplies at once: a power of two up
            to `window`. A thread holds the products of so many with every query head of the
            group.
        ring_depth: If not 0, TMA streams the cached tokens through as many pages of SMEM, with
            `num_warps * window` tokens each. See `_CacheRing`.
        on_tensor_cores: Whether tensor cores multiply, which only Hopper can (`CacheProducts`). It
            takes a ring, a window of 16, heads of 64 elements in `bf16`, whole warpgroups, and a
            multiple of 8 query heads per KV head.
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
        sinks: `[num_heads]`: for each query head, the score of a token whose value is zero. `scale`
            does not apply to it. Not used without `has_sinks`.
        dst: The result, `[rows, num_heads, head_dim]`.
        cache_descs: What `describe_cache` returned for `k_cache`, and then for `v_cache`. Not used
            without a ring.
        mbars: `2 * ring_depth` mbarriers.
        smem: Room for `num_warps * group * (head_dim + 4)` floats, or with tensor cores for
            `attention_floats_on_tensor_cores`, and then from the next multiple of 1024 bytes on for
            the ring.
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
    comptime num_states = _num_states[num_warps, on_tensor_cores]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps

    for r in range(row_start, row_end):
        _attend_to_slice[
            num_heads,
            num_kv_heads,
            head_dim,
            has_qk_norm,
            has_sinks,
            sliding_window,
            num_warps,
            window,
            tokens_at_once,
            ring_depth,
            on_tensor_cores,
            1,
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
            cache_descs,
            mbars,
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
                    var merged = State.merge_head[num_states](smem, 0, g, lane)
                    _store_result[num_heads, head_dim](dst, r, h_kv * group + g, lane, merged)
        barrier()


@inline(.always)
def decode_attention_split[
    dtype: DType,
    num_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    has_qk_norm: Bool,
    has_sinks: Bool,
    sliding_window: Int,
    num_warps: Int,
    first_warp: Int,
    window: Int,
    tokens_at_once: Int,
    ring_depth: Int,
    on_tensor_cores: Bool,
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
    sinks: MutPointer[Scalar[dtype], _],
    partial: MutPointer[Float32, _],
    cache_descs: MutPointer[TMADescriptor, _],
    mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared],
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
    the softmax of each query head to `partial`. Slice 0 also handles the new token and the sinks.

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
    comptime num_states = _num_states[num_warps, on_tensor_cores]

    var lane = tid % WARP_SIZE
    var w = tid // WARP_SIZE - first_warp
    var active = w >= 0 and w < num_warps
    _attend_to_slice[
        num_heads,
        num_kv_heads,
        head_dim,
        has_qk_norm,
        has_sinks,
        sliding_window,
        num_warps,
        window,
        tokens_at_once,
        ring_depth,
        on_tensor_cores,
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
        cache_descs,
        mbars,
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
                var merged = State.merge_head[num_states](smem, 0, g, lane)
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
    def add_sink(mut self, g: Int, score: Float32):
        """Adds a token whose value is zero to head `g`, which has no tokens yet.

        Args:
            g: The head.
            score: The score of the token, in powers of two.
        """
        self.peak[g] = score
        self.total[g] = 1.0

    @inline(.always)
    def raise_peak[
        window: Int
    ](mut self, scores: StaticTuple[Float32, Self.num_heads]) -> StaticTuple[
        Float32, Self.num_heads
    ]:
        """Prepares for `window` more tokens, which `add_token` then adds one by one.

        Args:
            scores: The scores of token `lane % window` for each head, in powers of two. A token
                with `_NO_TOKEN` as its score adds nothing.

        Returns:
            The weights of token `lane % window` for each head.
        """
        var weights = scores
        comptime for g in range(Self.num_heads):
            var new_peak = math_max(self.peak[g], _max_over_window[window](scores[g]))
            var decay = exp2(self.peak[g] - new_peak)
            weights[g] = exp2(scores[g] - new_peak)
            self.peak[g] = new_peak
            self.total[g] = self.total[g] * decay
            self.weighted_sum[g] = self.weighted_sum[g] * decay
        return weights

    @inline(.always)
    def add_token[
        u: Int
    ](mut self, weights: StaticTuple[Float32, Self.num_heads], elems: SIMD[_, Self.E]):
        """Adds token `u` of a window.

        Args:
            weights: What `raise_peak` returned for the window.
            elems: This lane's elements of the token's value, which all heads share.
        """
        var value = widen(elems)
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
    has_sinks: Bool,
    sliding_window: Int,
    num_warps: Int,
    window: Int,
    tokens_at_once: Int,
    ring_depth: Int,
    on_tensor_cores: Bool,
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
    sinks: MutPointer[Scalar[dtype], _],
    cache_descs: MutPointer[TMADescriptor, _],
    mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared],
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
    """Leaves in `smem` the softmaxes over disjoint tokens of slice `split_idx`, `_num_states` of them.
    Without tensor cores, each warp has one. The new token and the sinks belong to the first of slice 0.

    Every thread of the CTA calls this, and it ends with a `barrier()`. Those whose `w` is not in
    `0..num_warps` only wait.
    """
    comptime E = head_dim // WARP_SIZE
    comptime group = num_heads // num_kv_heads
    comptime qkv_stride = (num_heads + 2 * num_kv_heads) * head_dim
    comptime kv_stride = num_kv_heads * head_dim
    comptime State = _RunningSoftmax[E, group]
    comptime num_parts = window // tokens_at_once
    # Whether each value is loaded right after, or read right before, the only use of the one that it
    # replaces. The additions of a token's weights then cannot move behind the loads of later tokens.
    # The compiler did move them, and kept the shuffled weights of all tokens and heads in registers.
    comptime one_by_one = num_parts > 1

    var active = w >= 0 and w < num_warps
    var p = Int(pos[unsafe_offset=r])
    # The new token is one of the window's, so one less comes from the cache.
    var first = max(p - (sliding_window - 1), 0) if sliding_window > 0 else 0
    var slice_len = (p - first + num_splits - 1) // num_splits
    var start = first + split_idx * slice_len
    var end = min(start + slice_len, p)
    var cache_at = (r * s_max) * kv_stride + h_kv * head_dim + lane * E
    comptime Ring = _CacheRing[dtype, head_dim, num_warps, window, ring_depth]
    comptime ring_at = _TensorCoreRooms[group, num_warps].end if on_tensor_cores else (
        num_warps * group * State.num_floats
    )
    var ring = Ring(
        smem.unsafe_offset(_aligned_floats(ring_at)),
        start,
        end,
        r * s_max,
        h_kv * head_dim,
    )
    # A warp that does not compute has a window behind the last token, and loads nothing.
    var tokens = _TokenWindow[dtype, E, window](start + w if active else end, end)
    comptime if ring_depth > 0:
        # Requested before the wait for the queries, which hides the trip to memory. The pages only
        # hold cached tokens of earlier steps, so nothing in this step writes them.
        if w == 0 and lane == 0:
            Ring.init(mbars)
            for page in range(min(ring_depth, ring.num_pages)):
                ring.load(cache_descs, mbars, page)
        barrier()
    else:
        tokens.load_keys[kv_stride, num_warps](k_cache, cache_at)
        tokens.load_values[kv_stride, num_warps](v_cache, cache_at)
    wait_for_input()

    if active:
        var scale_log2 = scale * _LOG2_E
        var row = qkv.unsafe_offset(r * qkv_stride + lane * E)
        var q = _load_queries[E, group, has_qk_norm](row, h_kv, q_norm, cos, sin, p, lane, eps)
        var state = State()
        if split_idx == 0 and w == 0:
            comptime if has_sinks:
                comptime for g in range(group):
                    var sink = widen(sinks[unsafe_offset=h_kv * group + g])
                    state.add_sink(g, sink * _LOG2_E)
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
        comptime if on_tensor_cores:
            if w == 0:
                comptime for g in range(group):
                    state.store_head[g](smem.unsafe_offset(g * State.num_floats), lane)
            _add_pages_on_tensor_cores[group=group](
                q, ring, cache_descs, mbars, smem, end - start, scale_log2, w, lane
            )
        elif ring_depth > 0:
            for page in range(ring.num_pages):
                # The page before the last one is free once the slowest warp is done with it. To wait
                # for the last one would make this warp wait for the others in every step.
                if w == 0 and lane == 0 and page > 0 and page - 1 + ring_depth < ring.num_pages:
                    ring.wait_empty(mbars, page - 1)
                    ring.load(cache_descs, mbars, page - 1 + ring_depth)
                ring.wait_full(mbars, page)
                var at = w * head_dim + lane * E
                var waiting = StaticTuple[_PartialSums, group](fill=_PartialSums(fill=Float32(0.0)))
                var penalty = _NO_TOKEN
                var scores = StaticTuple[Float32, group](fill=_NO_TOKEN)
                comptime for part in range(num_parts):
                    comptime first_token = part * tokens_at_once
                    comptime for u in range(first_token, first_token + tokens_at_once):
                        tokens.keys[u] = tokens.read_token[u, head_dim, num_warps](
                            ring.keys(page), at
                        )
                    var products = _dot_products[first_token, tokens_at_once](q, tokens.keys)
                    comptime if part == num_parts - 1:
                        comptime if not one_by_one:
                            tokens.values = tokens.read_page[head_dim, num_warps](
                                ring.values(page), at
                            )
                        if tokens.contains[num_warps](lane % window):
                            penalty = 0.0
                    comptime for g in range(group):
                        var sum = _add_part[part, tokens_at_once](
                            waiting[g], _exchange_sums(products[g], lane), lane
                        )
                        comptime if part == num_parts - 1:
                            scores[g] = _sum_over_lanes[window](sum, lane) * scale_log2 + penalty
                var weights = state.raise_peak[window](scores)
                comptime for u in range(window):
                    comptime if one_by_one:
                        tokens.values[u] = tokens.read_token[u, head_dim, num_warps](
                            ring.values(page), at
                        )
                    state.add_token[u](weights, tokens.values[u])
                syncwarp()
                if lane == 0:
                    ring.release(mbars, page)
                tokens.first += window * num_warps
        # Without a ring. With one, every token is behind the last by now.
        while ring_depth == 0 and tokens.first < end:
            # The keys of the next window are loaded into the registers of this one as soon as the
            # scores no longer need them, and likewise the values. So loads are on their way
            # during most of the arithmetic, without registers for a second window.
            var values = tokens.values
            var waiting = StaticTuple[_PartialSums, group](fill=_PartialSums(fill=Float32(0.0)))
            var penalty = _NO_TOKEN
            var scores = StaticTuple[Float32, group](fill=_NO_TOKEN)
            comptime for part in range(num_parts):
                comptime first_token = part * tokens_at_once
                var products = _dot_products[first_token, tokens_at_once](q, tokens.keys)
                comptime if part == 0:
                    if tokens.contains[num_warps](lane % window):
                        penalty = 0.0
                    tokens.first += window * num_warps
                comptime for u in range(first_token, first_token + tokens_at_once):
                    tokens.keys[u] = tokens.load_token[u, kv_stride, num_warps](k_cache, cache_at)
                comptime for g in range(group):
                    var sum = _add_part[part, tokens_at_once](
                        waiting[g], _exchange_sums(products[g], lane), lane
                    )
                    comptime if part == num_parts - 1:
                        scores[g] = _sum_over_lanes[window](sum, lane) * scale_log2 + penalty
            var weights = state.raise_peak[window](scores)
            comptime for u in range(window):
                state.add_token[u](weights, values[u])
                comptime if one_by_one:
                    tokens.values[u] = tokens.load_token[u, kv_stride, num_warps](v_cache, cache_at)
            comptime if not one_by_one:
                tokens.load_values[kv_stride, num_warps](v_cache, cache_at)
        comptime if not on_tensor_cores:
            comptime for g in range(group):
                state.store_head[g](smem.unsafe_offset((w * group + g) * State.num_floats), lane)
    barrier()


# =======================================================================
# Cached tokens on tensor cores
# =======================================================================


comptime _num_states[num_warps: Int, on_tensor_cores: Bool] = (
    1 + num_warps // WARPS_PER_WG if on_tensor_cores else num_warps
)
"""How many softmaxes `_attend_to_slice` leaves: one for each warp, or one for the new token and one for
each warpgroup."""


struct _TensorCoreRooms[group: Int, num_warps: Int]:
    """Where attention on tensor cores keeps what in SMEM, in floats, before the ring."""

    comptime Products = CacheProducts[Self.group]
    comptime num_wgs = Self.num_warps // WARPS_PER_WG
    comptime states = _num_states[Self.num_warps, True] * Self.group * (
        CACHE_ROWS + _RunningSoftmax[2, Self.group].HEADER_FLOATS
    )
    comptime queries = _aligned_floats(Self.states)
    comptime weights = Self.queries + Self.Products.query_elems // 2
    """Of each warpgroup in turn."""
    comptime by_warp = Self.weights + Self.num_wgs * Self.Products.weight_elems // 2
    """`[num_warps, group]` numbers that the warps exchange."""
    comptime end = Self.by_warp + Self.num_warps * Self.group


def attention_floats_on_tensor_cores[group: Int, num_warps: Int]() -> Int:
    """Returns the floats that attention on tensor cores needs in SMEM besides its ring."""
    return _TensorCoreRooms[group, num_warps].end


@inline(.always)
def _add_pages_on_tensor_cores[
    dtype: DType,
    E: Int,
    head_dim: Int,
    num_warps: Int,
    window: Int,
    depth: Int,
    //,
    group: Int,
](
    q: StaticTuple[SIMD[.float32, E], group],
    ring: _CacheRing[dtype, head_dim, num_warps, window, depth],
    cache_descs: MutPointer[TMADescriptor, _],
    mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared],
    smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
    num_tokens: Int,
    scale_log2: Float32,
    w: Int,
    lane: Int,
):
    """Attends to the `num_tokens` tokens of `ring`. The softmax of warpgroup `i` is then state `1 + i`
    in `smem`. All `num_warps` warps call this.

    In each page a warpgroup has 64 tokens. All warpgroups scale the weights of a head by the same peak,
    so a thread can keep its own elements of the sums and scale them by itself.
    """
    comptime Rooms = _TensorCoreRooms[group, num_warps]
    comptime Products = CacheProducts[group]
    comptime State = _RunningSoftmax[E, group]
    comptime assert dtype == .bfloat16 and head_dim == CACHE_ROWS, "TMA rows must have 128 bytes"
    comptime assert num_warps % WARPS_PER_WG == 0, "WGMMA takes whole warpgroups"
    comptime assert window * WARPS_PER_WG == CACHE_ROWS, "a warpgroup takes 64 tokens of a page"
    comptime num_threads = Int32(num_warps * WARP_SIZE)
    # `barrier()` has number 0, and waits for threads that do not compute, too.
    comptime BARRIER = 1

    var wg = w // WARPS_PER_WG
    var tid_in_wg = (w % WARPS_PER_WG) * WARP_SIZE + lane
    var queries = smem.unsafe_offset(Rooms.queries).unsafe_bitcast[BFloat16]()
    var weights = (
        smem.unsafe_offset(Rooms.weights)
        .unsafe_bitcast[BFloat16]()
        .unsafe_offset(wg * Products.weight_elems)
    )
    var by_warp = smem.unsafe_offset(Rooms.by_warp)
    if w == 0:
        comptime for g in range(group):
            Products.store_query(queries, g, lane * E, q[g])
    fence_async_view_proxy()
    named_barrier[num_threads](BARRIER)

    var peak = Products.Heads(_NO_PEAK)
    var total = Products.Heads(0.0)
    var sums = Products.Rows(fill=0.0)
    for page in range(ring.num_pages):
        if w == 0 and lane == 0 and page > 0 and page - 1 + depth < ring.num_pages:
            ring.wait_empty(mbars, page - 1)
            ring.load(cache_descs, mbars, page - 1 + depth)
        ring.wait_full(mbars, page)
        var own_page = wg * CACHE_ROWS * head_dim
        var keys = ring.keys(page).unsafe_offset(own_page).unsafe_bitcast[BFloat16]()
        var values = ring.values(page).unsafe_offset(own_page).unsafe_bitcast[BFloat16]()
        # Of this warpgroup, in this page.
        var end = num_tokens - (page * ring.tokens + wg * CACHE_ROWS)

        var scores = Products.scores(keys, queries)
        comptime for half in range(2):
            var exists = Products.row[half](tid_in_wg) < end
            scores[half] = scores[half] * scale_log2 if exists else Products.Heads(_NO_TOKEN)
        var largest = _over_tokens_of_warp[take_max=True](math_max(scores[0], scores[1]))
        _store_heads[group](by_warp, w, lane, largest)
        named_barrier[num_threads](BARRIER)
        var new_peak = peak
        comptime for other in range(num_warps):
            new_peak = math_max(new_peak, _heads_of_warp[group](by_warp, other, lane))
        var decay = exp2(peak - new_peak)
        peak = new_peak
        total *= decay
        comptime for half in range(2):
            scores[half] = exp2(scores[half] - new_peak)
            total += scores[half]
        Products.store_weights(weights, tid_in_wg, scores)
        if end < CACHE_ROWS:
            _clear_values(values, max(end, 0), tid_in_wg)
        # Tensor cores read through the async proxy.
        fence_async_view_proxy()
        named_barrier[num_threads](BARRIER)

        var added = Products.weighted_sums(values, weights)
        comptime for half in range(2):
            sums[half] = sums[half] * decay + added[half]
        syncwarp()
        if lane == 0:
            ring.release(mbars, page)

    # No warp still reads the peaks: all came through the second barrier of the last page.
    _store_heads[group](by_warp, w, lane, _over_tokens_of_warp[take_max=False](total))
    named_barrier[num_threads](BARRIER)
    var state = smem.unsafe_offset((1 + wg) * group * State.num_floats)
    var total_of_wg = Products.Heads(0.0)
    comptime for other in range(WARPS_PER_WG):
        total_of_wg += _heads_of_warp[group](by_warp, wg * WARPS_PER_WG + other, lane)
    comptime for i in range(Products.own_heads):
        var head = state.unsafe_offset(Products.head[i](tid_in_wg) * State.num_floats)
        if tid_in_wg < 4:
            head[unsafe_offset=0] = peak[i]
            head[unsafe_offset=1] = total_of_wg[i]
        comptime for half in range(2):
            var at = State.HEADER_FLOATS + Products.row[half](tid_in_wg)
            head[unsafe_offset=at] = sums[half][i]


@inline(.always)
def _over_tokens_of_warp[
    n: SIMDLength, //, take_max: Bool
](heads: SIMD[.float32, n]) -> SIMD[.float32, n]:
    """Returns the maximum or the sum over the lanes that have the same heads: every fourth one."""
    var result = heads
    comptime for level in range(2, log2_floor(WARP_SIZE)):
        var others = SIMD[.float32, n](0.0)
        comptime for i in range(Int(n)):
            others[i] = warp.shuffle_xor(result[i], UInt32(1 << level))
        comptime if take_max:
            result = math_max(result, others)
        else:
            result += others
    return result


@inline(.always)
def _store_heads[
    group: Int
](
    by_warp: MutPointer[Float32, _, address_space=_],
    w: Int,
    lane: Int,
    heads: CacheProducts[group].Heads,
):
    """Writes a number for each head, for the other warps. All lanes of warp `w` call this."""
    if lane < 4:
        comptime for i in range(CacheProducts[group].own_heads):
            by_warp[unsafe_offset=w * group + CacheProducts[group].head[i](lane)] = heads[i]


@inline(.always)
def _heads_of_warp[
    group: Int
](by_warp: MutPointer[Float32, _, address_space=_], w: Int, lane: Int) -> CacheProducts[
    group
].Heads:
    """Returns what warp `w` wrote for the heads of this lane."""
    var heads = CacheProducts[group].Heads(0.0)
    comptime for i in range(CacheProducts[group].own_heads):
        heads[i] = by_warp[unsafe_offset=w * group + CacheProducts[group].head[i](lane)]
    return heads


@inline(.always)
def _clear_values(
    values: MutPointer[BFloat16, _, address_space=_], first_token: Int, tid_in_wg: Int
):
    """Writes zeros over the values of a warpgroup's tokens from `first_token` on, which do not exist.
    A weight of zero is not enough: a cache may hold numbers there that are not finite."""
    comptime VEC = 8
    comptime vecs_per_token = CACHE_ROWS // VEC
    for vec in range(tid_in_wg, CACHE_ROWS * vecs_per_token, WARPS_PER_WG * WARP_SIZE):
        if vec // vecs_per_token >= first_token:
            store_aligned[VEC](values, vec * VEC, SIMD[.bfloat16, VEC](0.0))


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
    def read_page[
        head_dim: Int, num_warps: Int
    ](
        self,
        page: MutPointer[Scalar[Self.dtype], _, address_space=AddressSpace.shared],
        at: Int,
    ) -> StaticTuple[Self.Vec, Self.size]:
        """Returns this lane's elements of the keys or the values in a page of a `_CacheRing`, where
        those of the first token are at `at`."""
        var read = StaticTuple[Self.Vec, Self.size](fill=Self.Vec(0.0))
        comptime for u in range(Self.size):
            read[u] = self.read_token[u, head_dim, num_warps](page, at)
        return read

    @inline(.always)
    def read_token[
        u: Int, head_dim: Int, num_warps: Int
    ](
        self,
        page: MutPointer[Scalar[Self.dtype], _, address_space=AddressSpace.shared],
        at: Int,
    ) -> Self.Vec:
        """Returns what `read_page` returns for token `u` of the window."""
        var elems = Self.Vec(0.0)
        if self.contains[num_warps](u):
            elems = load_aligned[Self.E](page, at + u * num_warps * head_dim)
        return elems

    @inline(.always)
    def _load[
        stride: Int, num_warps: Int
    ](self, cache: MutPointer[Scalar[Self.dtype], _], cache_at: Int) -> StaticTuple[
        Self.Vec, Self.size
    ]:
        var loaded = StaticTuple[Self.Vec, Self.size](fill=Self.Vec(0.0))
        comptime for u in range(Self.size):
            loaded[u] = self.load_token[u, stride, num_warps](cache, cache_at)
        return loaded

    @inline(.always)
    def load_token[
        u: Int, stride: Int, num_warps: Int
    ](self, cache: MutPointer[Scalar[Self.dtype], _], cache_at: Int) -> Self.Vec:
        """Starts to load this lane's elements of the key or value of token `u` of the window."""
        var elems = Self.Vec(0.0)
        if self.contains[num_warps](u):
            var at = self.first + u * num_warps
            elems = load_aligned[Self.E](cache, cache_at + at * stride)
        return elems


# =======================================================================
# Cached tokens in SMEM
# =======================================================================


@inline(.always)
def _aligned_floats(count: Int) -> Int:
    """Returns the smallest multiple of 1024 bytes that holds `count` floats, in floats."""
    return (count + 255) // 256 * 256


comptime _CacheTile[dtype: DType, tokens: Int, head_dim: Int] = TMATensorTile[
    dtype,
    Coord(Idx[tokens], Idx[head_dim]),
    Coord(Idx[tokens], Idx[head_dim]),
    is_k_major=True,
]
"""The descriptor of a KV cache, of which TMA copies `tokens` tokens of one KV head at once."""


def describe_cache[
    dtype: DType, //, tokens: Int, head_dim: Int, on_tensor_cores: Bool
](ctx: DeviceContext, cache: TileTensor[dtype, _, _]) raises -> TMADescriptor:
    """Returns the descriptor with which attention streams a KV cache.

    Parameters:
        dtype: The dtype of the cache.
        tokens: The tokens of a page: `num_warps * window` of the kernel.
        head_dim: Elements per head.
        on_tensor_cores: As for the kernel. Tensor cores want the 16-byte pieces of a row permuted.

    Args:
        ctx: The device of the cache.
        cache: `[rows * s_max, num_kv_heads * head_dim]`.
    """
    return create_tensor_tile[
        Coord(Idx[tokens], Idx[head_dim]),
        k_major_tma=True,
        swizzle_mode=(
            TensorMapSwizzle.SWIZZLE_128B if on_tensor_cores else TensorMapSwizzle.SWIZZLE_NONE
        ),
        __desc_shape=Coord(Idx[tokens], Idx[head_dim]),
    ](ctx, cache).descriptor


struct _CacheRing[dtype: DType, head_dim: Int, num_warps: Int, window: Int, depth: Int](
    TrivialRegisterPassable
):
    """The cached tokens of one Task, which TMA streams through `depth` pages of SMEM.

    A page holds the keys and then the values of `num_warps * window` consecutive tokens, and warp
    `w` takes tokens `w`, `w + num_warps`, ... of it. All pages but the one in use can be on their way
    at the same time, which is more than registers can hold.

    Page `i` of the stream lies in page `i % depth` of the ring. An mbarrier's phase flips each time
    it completes, so the parity of `i // depth` is the phase to wait for.
    """

    comptime Page = MutPointer[
        Scalar[Self.dtype], MutUntrackedOrigin, address_space=AddressSpace.shared
    ]
    comptime tokens = Self.num_warps * Self.window
    comptime elems = Self.tokens * Self.head_dim
    """Of the keys of a page, and of its values."""

    var pages: Self.Page
    var num_pages: Int
    """Of the stream."""
    var cache_row: Int
    """The row of the cache with the first token, counting all rows of the batch."""
    var cache_col: Int

    @inline(.always)
    def __init__(
        out self,
        smem: MutPointer[Float32, _, address_space=AddressSpace.shared],
        start: Int,
        end: Int,
        row_at: Int,
        cache_col: Int,
    ):
        """The tokens `start..end` of the row whose token 0 is in row `row_at` of the cache."""
        self.pages = rebind[Self.Page](smem.unsafe_bitcast[Scalar[Self.dtype]]())
        self.num_pages = max(end - start + Self.tokens - 1, 0) // Self.tokens
        self.cache_row = row_at + start
        self.cache_col = cache_col

    @staticmethod
    @inline(.always)
    def init(mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared]):
        """Initializes the mbarriers. One thread calls this, before a `barrier()`."""
        comptime for i in range(Self.depth):
            mbars[unsafe_offset=i].init(1)
            mbars[unsafe_offset=Self.depth + i].init(Int32(Self.num_warps))
        fence_new_mbarriers()

    @inline(.always)
    def keys(self, page: Int) -> Self.Page:
        return self.pages.unsafe_offset(page % Self.depth * 2 * Self.elems)

    @inline(.always)
    def values(self, page: Int) -> Self.Page:
        return self.keys(page).unsafe_offset(Self.elems)

    @inline(.always)
    def load(
        self,
        descs: MutPointer[TMADescriptor, _],
        mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared],
        page: Int,
    ):
        """Starts to load page `page` of the stream. One thread calls this, once it is free."""
        comptime Tile = _CacheTile[Self.dtype, Self.tokens, Self.head_dim]
        comptime layout = row_major[Self.tokens, Self.head_dim]()
        ref full = mbars[unsafe_offset=page % Self.depth]
        full.expect_bytes(Int32(2 * Self.elems * size_of[Self.dtype]()))
        var at = (self.cache_col, self.cache_row + page * Self.tokens)
        descs.unsafe_bitcast[Tile]()[].async_copy(TileTensor(self.keys(page), layout), full, at)
        descs.unsafe_offset(1).unsafe_bitcast[Tile]()[].async_copy(
            TileTensor(self.values(page), layout), full, at
        )

    @inline(.always)
    def wait_full(
        self, mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared], page: Int
    ):
        mbars[unsafe_offset=page % Self.depth].wait(UInt32(page // Self.depth & 1))

    @inline(.always)
    def wait_empty(
        self, mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared], page: Int
    ):
        mbars[unsafe_offset=Self.depth + page % Self.depth].wait(UInt32(page // Self.depth & 1))

    @inline(.always)
    def release(
        self, mbars: MutPointer[SharedMemBarrier, _, address_space=AddressSpace.shared], page: Int
    ):
        """Says that a warp is done with a page. One of its lanes calls this."""
        _ = mbars[unsafe_offset=Self.depth + page % Self.depth].arrive()


@inline(.always)
def _dot_products[
    dtype: DType, E: Int, group: Int, window: Int, //, first: Int, count: Int
](
    q: StaticTuple[SIMD[.float32, E], group], keys: StaticTuple[SIMD[dtype, E], window]
) -> StaticTuple[StaticTuple[Float32, count], group]:
    """This lane's part of the dot product of every query with each of `count` keys, from key
    `first` on."""
    comptime assert first + count <= window, "there are not so many keys"
    var parts = StaticTuple[StaticTuple[Float32, count], group](
        fill=StaticTuple[Float32, count](fill=Float32(0.0))
    )
    comptime for u in range(count):
        var k = widen(keys[first + u])
        comptime for g in range(group):
            var part = q[g][0] * k[0]
            comptime for i in range(1, E):
                part = q[g][i].fma(k[i], part)
            parts[g][u] = part
    return parts


@inline(.always)
def _sum_over_lanes[count: Int](part: Float32, lane: Int) -> Float32:
    """Finishes `count` sums over the warp, of which `_exchange_sums` left this lane one."""
    var sum = part
    comptime for level in range(log2_floor(count), log2_floor(WARP_SIZE)):
        sum += warp.shuffle_xor(sum, UInt32(1 << level))
    return sum


@inline(.always)
def _exchange_sums[
    count: Int, //, stride: Int = 1
](parts: StaticTuple[Float32, count], lane: Int) -> Float32:
    """Begins to sum each of `count` numbers over the warp. A lane goes on with number
    `lane // stride % count`, summed over the `count` lanes that differ from it only in that index.

    `warp.sum` would take 5 shuffles for each number. Here two lanes that exchange numbers also
    divide the work: one goes on with the first half of the sums and the other with the second. That
    takes `count - 1` shuffles until each lane has one sum left. `_sum_over_lanes` then takes one for
    every level of the tree that remains. For 4 sums, of which lane 0 gets the first:

        lane    0        1        2        3
        parts   0 1 2 3  0 1 2 3  0 1 2 3  0 1 2 3
                0 1      0 1      2 3      2 3          exchanged with lane ^ 2
                0        1        2        3            exchanged with lane ^ 1

    Parameters:
        count: A power of two. `count * stride` is at most 32.
        stride: A power of two. Lanes that differ in `lane % stride` have different numbers.
    """
    var sums = parts
    comptime for level in range(log2_floor(count)):
        comptime half = count >> (level + 1)
        var has_second_half = (lane & (half * stride)) != 0
        comptime for i in range(half):
            var kept = sums[i + half] if has_second_half else sums[i]
            var given = sums[i] if has_second_half else sums[i + half]
            sums[i] = kept + warp.shuffle_xor(given, UInt32(half * stride))
    return sums[0]


comptime _PartialSums = StaticTuple[Float32, log2_floor(WARP_SIZE) + 1]
"""Element `i` stands for `2^i` parts of a window, and waits for as many more."""


@inline(.always)
def _add_part[
    part: Int, stride: Int
](mut waiting: _PartialSums, sum: Float32, lane: Int) -> Float32:
    """Continues `_exchange_sums` over the parts of a window, of `stride` numbers each.

    Call it for every part, in order. Two sums are exchanged as soon as both are there, like
    the carry of a binary counter. That takes as many shuffles as to exchange all numbers at once.
    It also keeps few sums waiting, and `ptxas` spilled when all parts waited for the last one: the
    compiler had moved the additions of `_exchange_sums` to the end, so each sum took two registers.

    Parameters:
        part: The index of the part.
        stride: How many numbers a part has.

    Args:
        waiting: The sums that wait for later parts.
        sum: What `_exchange_sums` returned for the numbers of this part.
        lane: The index of the thread in its warp.

    Returns:
        After the last part, what `_exchange_sums` would return for the whole window.
    """
    comptime levels = count_trailing_zeros(part + 1)
    var carry = sum
    comptime for level in range(levels):
        carry = _exchange_sums[stride << level](
            StaticTuple[Float32, 2](waiting[level], carry), lane
        )
    waiting[levels] = carry
    return carry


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
    var products = _dot_products[0, 1](q, StaticTuple[_, 1](k))
    var scores = StaticTuple[Float32, group](fill=_NO_TOKEN)
    comptime for g in range(group):
        scores[g] = _sum_over_lanes[1](products[g][0], lane) * scale_log2
    var weights = state.raise_peak[1](scores)
    state.add_token[0](weights, v)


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
    var x = widen(load_aligned[E](row, at))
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
    var w = widen(load_aligned[E](weight, lane * E))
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
