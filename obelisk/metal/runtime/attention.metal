// One decode step of grouped-query attention.
//
// A threadgroup computes `QUERIES` query heads of one row over its part of the cached tokens. Its
// SIMD groups take turns with the tokens, a few at a time, and each keeps a running softmax: the
// largest score so far, the sum of `exp(score - largest)` and the values weighted with the same.
// When a larger score comes, both sums are scaled down. So the scores need no memory, and a token is
// read once.
//
// The lanes of a SIMD group share the elements of a head, so a lane has `HEAD_DIM / 32` of them.
//
// The new token takes part without a trip through the cache: the threadgroup with the last part
// computes its key itself. That one also appends the key and value to the cache, and no other
// thread reads that row in this dispatch.

/// Tokens that a SIMD group loads before it uses the first.
constant constexpr uint TOKENS_AT_ONCE = 4;

/// Eight elements, which is more than a vector of Metal can have.
template <typename T>
struct Eight {
    vec<T, 4> low, high;

    Eight() = default;
    explicit Eight(T x) : low(x), high(x) {}
    Eight(vec<T, 4> low, vec<T, 4> high) : low(low), high(high) {}
    template <typename U>
    explicit Eight(Eight<U> x) : low(vec<T, 4>(x.low)), high(vec<T, 4>(x.high)) {}
};

using Float8 = Eight<float>;
static inline Float8 operator+(Float8 x, Float8 y) { return Float8(x.low + y.low, x.high + y.high); }
static inline Float8 operator-(Float8 x, Float8 y) { return Float8(x.low - y.low, x.high - y.high); }
static inline Float8 operator*(Float8 x, Float8 y) { return Float8(x.low * y.low, x.high * y.high); }
static inline Float8 operator*(Float8 x, float y) { return Float8(x.low * y, x.high * y); }
static inline Float8 operator*(float x, Float8 y) { return y * x; }
static inline Float8 operator/(Float8 x, float y) { return Float8(x.low / y, x.high / y); }
static inline float dot(Float8 x, Float8 y) { return dot(x.low, y.low) + dot(x.high, y.high); }
static inline Float8 simd_shuffle(Float8 x, ushort lane) {
    return Float8(simd_shuffle(x.low, lane), simd_shuffle(x.high, lane));
}

template <typename T, uint SIZE>
struct Elements { using type = vec<T, SIZE>; };
template <typename T>
struct Elements<T, 8> { using type = Eight<T>; };

/// The elements of a head that a lane has: as type `T`, and to compute with.
template <typename C, typename T>
using HeadPartOf = typename Elements<T, C::HEAD_DIM / LANES>::type;
template <typename C>
using HeadPart = HeadPartOf<C, float>;

/// What some tokens add to a head.
template <typename C>
struct Partial {
    HeadPart<C> values;
    float largest;
    float weight;
};

/// Floats between two partials in memory.
template <typename C>
constexpr uint partial_stride() { return C::HEAD_DIM + 4; }

template <typename C, typename P>
static inline void store_partial(P to, thread const Partial<C>& partial, uint lane) {
    for (uint e = 0; e < C::HEAD_DIM / LANES; ++e) {
        to[lane * (C::HEAD_DIM / LANES) + e] = ((thread const float*)&partial.values)[e];
    }
    if (lane == 0) {
        to[C::HEAD_DIM] = partial.largest;
        to[C::HEAD_DIM + 1] = partial.weight;
    }
}

/// Adds up `count` partials that are `stride` floats apart, and leaves the sums unscaled.
template <typename C, typename P>
static inline Partial<C> merge_partials(P from, uint count, uint stride, uint lane) {
    float largest = -INFINITY;
    for (uint i = 0; i < count; ++i) {
        largest = max(largest, float(from[i * stride + C::HEAD_DIM]));
    }
    Partial<C> merged = {HeadPart<C>(0.0f), largest, 0.0f};
    for (uint i = 0; i < count; ++i) {
        const P partial = from + i * stride;
        const float weight = partial[C::HEAD_DIM + 1];
        // A partial without tokens has a largest score of minus infinity and a weight of zero.
        const float scale = weight > 0.0f ? exp(partial[C::HEAD_DIM] - largest) : 0.0f;
        merged.weight += scale * weight;
        for (uint e = 0; e < C::HEAD_DIM / LANES; ++e) {
            ((thread float*)&merged.values)[e] += scale * partial[lane * (C::HEAD_DIM / LANES) + e];
        }
    }
    return merged;
}

/// Rotates pairs `(i, i + HEAD_DIM / 2)` of a head by the angles of `position`. The other element of
/// a pair is in the lane 16 further. A model without tables does not rotate.
template <typename C>
static inline HeadPart<C> rotate(
    HeadPart<C> x, device const float* cos_table, device const float* sin_table, uint position, uint lane
) {
    if (cos_table == nullptr) return x;
    const HeadPart<C> other = simd_shuffle(x, ushort(lane ^ 16));
    const uint pair = position * 16 + (lane & 15);
    const HeadPart<C> c = ((device const HeadPart<C>*)cos_table)[pair];
    const HeadPart<C> s = ((device const HeadPart<C>*)sin_table)[pair];
    return lane < 16 ? x * c - other * s : x * c + other * s;
}

/// Scales a head to a root mean square of 1, and then by `gain`. Without a gain it does nothing.
template <typename C, typename E>
static inline HeadPart<C> normalize_head(HeadPart<C> x, device const E* gain, uint lane) {
    if (gain == nullptr) return x;
    const float mean = simd_sum(dot(x, x)) / float(C::HEAD_DIM);
    return x * rsqrt(mean + C::EPS) * HeadPart<C>(((device const HeadPartOf<C, E>*)gain)[lane]);
}

/// Computes one task, up to the partials of each SIMD group, which it leaves in `shared`.
template <typename C>
static void attend_to_part(
    device const typename C::Element* qkv,
    device typename C::Element* k_cache,
    device typename C::Element* v_cache,
    device const float* cos_table,
    device const float* sin_table,
    device const int* positions,
    device const typename C::Element* q_gain,
    device const typename C::Element* k_gain,
    device const typename C::Element* sinks,
    threadgroup float* shared,
    uint task,
    Place at
) {
    using E = HeadPartOf<C, typename C::Element>;
    using V = HeadPart<C>;
    constexpr uint GROUP = C::HEADS / C::KV_HEADS;
    constexpr uint HEAD_TASKS = C::HEADS / C::QUERIES;

    const uint part = task % C::PARTS;
    const uint first_head = task / C::PARTS % HEAD_TASKS * C::QUERIES;
    const uint row = task / (C::PARTS * HEAD_TASKS);
    const uint kv_head = first_head / GROUP;

    const uint position = uint(positions[row]);
    // Head `h` of the row is at `heads[h * LANES + lane]`: first the queries, then keys and values.
    device const E* heads = (device const E*)qkv + row * (C::HEADS + 2 * C::KV_HEADS) * LANES + at.lane;

    V queries[C::QUERIES];
    Partial<C> sums[C::QUERIES];
    for (uint q = 0; q < C::QUERIES; ++q) {
        const V head = normalize_head<C>(V(heads[(first_head + q) * LANES]), q_gain, at.lane);
        queries[q] = rotate<C>(head, cos_table, sin_table, position, at.lane) * C::SCALE;
        sums[q] = {V(0.0f), -INFINITY, 0.0f};
    }

    device E* keys = (device E*)k_cache + (row * C::MAX_TOKENS * C::KV_HEADS + kv_head) * LANES + at.lane;
    device E* values = (device E*)v_cache + (row * C::MAX_TOKENS * C::KV_HEADS + kv_head) * LANES + at.lane;
    constexpr uint NEXT_TOKEN = C::KV_HEADS * LANES;

    if (part == C::PARTS - 1 && at.simdgroup == 0) {
        const V head = normalize_head<C>(V(heads[(C::HEADS + kv_head) * LANES]), k_gain, at.lane);
        const E key = E(rotate<C>(head, cos_table, sin_table, position, at.lane));
        const E value = heads[(C::HEADS + C::KV_HEADS + kv_head) * LANES];
        if (first_head % GROUP == 0) {
            keys[position * NEXT_TOKEN] = key;
            values[position * NEXT_TOKEN] = value;
        }
        for (uint q = 0; q < C::QUERIES; ++q) {
            const float score = simd_sum(dot(queries[q], V(key)));
            // A sink is the score of a token whose value is zero.
            const float sink = sinks == nullptr ? -INFINITY : float(sinks[first_head + q]);
            const float largest = max(score, sink);
            const float weight = exp(score - largest);
            sums[q] = {weight * V(value), largest, weight + exp(sink - largest)};
        }
    }

    // The cached tokens that a query attends to, besides the new one.
    const uint oldest = C::WINDOW != 0 && position + 1 > C::WINDOW ? position + 1 - C::WINDOW : 0;
    const uint num_tokens = position - oldest;
    const uint end = oldest + num_tokens * (part + 1) / C::PARTS;
    uint token = oldest + num_tokens * part / C::PARTS + at.simdgroup * TOKENS_AT_ONCE;
    for (; token < end; token += at.num_simdgroups * TOKENS_AT_ONCE) {
        V key[TOKENS_AT_ONCE], value[TOKENS_AT_ONCE];
        for (uint i = 0; i < TOKENS_AT_ONCE; ++i) {
            const uint which = min(token + i, end - 1);
            key[i] = V(keys[which * NEXT_TOKEN]);
            value[i] = V(values[which * NEXT_TOKEN]);
        }
        for (uint q = 0; q < C::QUERIES; ++q) {
            float scores[TOKENS_AT_ONCE];
            float largest = sums[q].largest;
            for (uint i = 0; i < TOKENS_AT_ONCE; ++i) {
                const float score = simd_sum(dot(queries[q], key[i]));
                scores[i] = token + i < end ? score : -INFINITY;
                largest = max(largest, scores[i]);
            }
            // Of the first tokens, this is exp(-infinity), and there is nothing to scale down.
            const float scale = exp(sums[q].largest - largest);
            sums[q].values = sums[q].values * scale;
            sums[q].weight *= scale;
            for (uint i = 0; i < TOKENS_AT_ONCE; ++i) {
                const float weight = exp(scores[i] - largest);
                sums[q].values = sums[q].values + weight * value[i];
                sums[q].weight += weight;
            }
            sums[q].largest = largest;
        }
    }

    for (uint q = 0; q < C::QUERIES; ++q) {
        const uint slot = at.simdgroup * C::QUERIES + q;
        store_partial<C>(shared + slot * partial_stride<C>(), sums[q], at.lane);
    }
}

/// A task is one part of `QUERIES` heads of a row, and a whole threadgroup works on it.
template <typename C>
static void attention(
    device const typename C::Element* qkv,
    device typename C::Element* k_cache,
    device typename C::Element* v_cache,
    device const float* cos,
    device const float* sin,
    device const int* positions,
    device const typename C::Element* q_gain,
    device const typename C::Element* k_gain,
    device const typename C::Element* sinks,
    FOR_ALL_CORES typename C::Element* out,
    FOR_ALL_CORES float* partials,
    threadgroup float* shared,
    Place at
) {
    using E = HeadPartOf<C, typename C::Element>;
    constexpr uint STRIDE = partial_stride<C>();
    constexpr uint TASKS = C::ROWS * C::HEADS / C::QUERIES * C::PARTS;
    for (uint task = at.threadgroup_index; task < TASKS; task += at.num_threadgroups) {
        if (!at.is_idle()) {
            attend_to_part<C>(
                qkv, k_cache, v_cache, cos, sin, positions, q_gain, k_gain, sinks, shared, task, at
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = at.is_idle() ? C::QUERIES : at.simdgroup; q < C::QUERIES; q += at.num_simdgroups) {
            const Partial<C> merged = merge_partials<C, threadgroup float*>(
                shared + q * STRIDE, at.num_simdgroups, C::QUERIES * STRIDE, at.lane
            );
            const uint part = task % C::PARTS;
            const uint head = task / C::PARTS * C::QUERIES + q;
            if (C::PARTS == 1) {
                ((FOR_ALL_CORES E*)out)[head * LANES + at.lane] = E(merged.values / merged.weight);
            } else {
                store_partial<C>(partials + (head * C::PARTS + part) * STRIDE, merged, at.lane);
            }
        }
        // The next task uses the same threadgroup memory.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Merges the parts of each query head. One SIMD group does this for one head.
template <typename C>
static void merge_attention(
    device const float* partials, FOR_ALL_CORES typename C::Element* out, Place at
) {
    using E = HeadPartOf<C, typename C::Element>;
    constexpr uint STRIDE = partial_stride<C>();
    for (uint head = at.first_task(); head < C::ROWS * C::HEADS; head += at.next_task()) {
        const Partial<C> merged = merge_partials<C, device const float*>(
            partials + head * C::PARTS * STRIDE, C::PARTS, STRIDE, at.lane
        );
        ((FOR_ALL_CORES E*)out)[head * LANES + at.lane] = E(merged.values / merged.weight);
    }
}
