// Grouped-query attention of a chunk: many tokens at once, `TOKENS` of each sequence.
//
// This is limited by arithmetic and not by memory, so it works with 8 x 8 matrices. Two kernels do it. The
// first writes the keys and values of the chunk to the cache. The second attends: a SIMD group computes
// 8 tokens of one query head, and goes through the cached tokens 8 at a time. For each query it keeps the
// running softmax that `attention.metal` describes.

/// The lane that has the element at `row` and `column` of a matrix. The inverse of `Tile`.
static inline ushort lane_of(ushort row, ushort column) {
    return ushort((row & 4) * 4 + (row & 3) * 2 + (column & 4) * 2 + (column & 2) / 2);
}

/// Of a matrix of which each lane has `x`, the two elements that it has of the transposed one.
static inline float2 transposed(float2 x, Tile tile) {
    const float2 first = simd_shuffle(x, lane_of(tile.column, tile.row));
    const float2 second = simd_shuffle(x, lane_of(tile.column + 1, tile.row));
    return float2(first[tile.row & 1], second[tile.row & 1]);
}

/// Writes the keys and values of the chunk to the cache. A task is one key/value head of a token.
template <typename C>
static void append_chunk(
    device const typename C::Element* qkv,
    FOR_ALL_CORES typename C::Element* k_cache,
    FOR_ALL_CORES typename C::Element* v_cache,
    device const float* cos_table,
    device const float* sin_table,
    device const int* positions,
    device const typename C::Element* k_gain,
    Place at
) {
    using E = HeadPartOf<C, typename C::Element>;
    for (uint task = at.first_task(); task < C::ROWS * C::KV_HEADS; task += at.next_task()) {
        const uint row = task / C::KV_HEADS;
        const uint head = task % C::KV_HEADS;
        const uint position = uint(positions[row]);
        // What fills up a chunk repeats a token. Only one core may write each position.
        if (row % C::TOKENS > 0 && uint(positions[row - 1]) == position) continue;
        device const E* heads = (device const E*)qkv + row * (C::HEADS + 2 * C::KV_HEADS) * LANES + at.lane;
        const HeadPart<C> key = normalize_head<C>(
            HeadPart<C>(heads[(C::HEADS + head) * LANES]), k_gain, at.lane
        );
        const uint place = row / C::TOKENS * C::MAX_TOKENS + position;
        const uint slot = (place * C::KV_HEADS + head) * LANES + at.lane;
        ((FOR_ALL_CORES E*)k_cache)[slot] = E(rotate<C>(key, cos_table, sin_table, position, at.lane));
        ((FOR_ALL_CORES E*)v_cache)[slot] = heads[(C::HEADS + C::KV_HEADS + head) * LANES];
    }
}

/// Attends from the chunk to the cache. A task is 8 tokens of one query head, and has a threadgroup with one
/// SIMD group, whose `shared` memory holds the rotated queries.
template <typename C>
static void attend_chunk(
    device const typename C::Element* qkv,
    device const typename C::Element* k_cache,
    device const typename C::Element* v_cache,
    device const float* cos_table,
    device const float* sin_table,
    device const int* positions,
    device const typename C::Element* q_gain,
    device const typename C::Element* sinks,
    FOR_ALL_CORES typename C::Element* out,
    threadgroup float* shared,
    Place at
) {
    using E2 = vec<typename C::Element, 2>;
    constexpr uint BLOCKS = C::HEAD_DIM / 8;
    constexpr uint GROUP = C::HEADS / C::KV_HEADS;
    constexpr uint QKV = (C::HEADS + 2 * C::KV_HEADS) * C::HEAD_DIM;
    constexpr uint CACHED = C::KV_HEADS * C::HEAD_DIM;
    const Tile tile(at.lane);
    for (uint task = at.first_task(); task < (C::ROWS + 7) / 8 * C::HEADS; task += at.next_task()) {
        const uint head = task % C::HEADS;
        const uint first_row = task / C::HEADS * 8;
        const uint first_place = first_row / C::TOKENS * C::MAX_TOKENS;

        // The queries of this lane's row, and then all of them transposed.
        const uint row = min(first_row + tile.row, C::ROWS - 1);
        const uint position = uint(positions[row]);
        device const E2* query = (device const E2*)(qkv + row * QKV + head * C::HEAD_DIM + tile.column);
        float2 mine[BLOCKS];
        for (uint b = 0; b < BLOCKS; ++b) mine[b] = float2(query[b * 4]);
        if (q_gain != nullptr) {
            float squares = 0.0f;
            for (uint b = 0; b < BLOCKS; ++b) squares += dot(mine[b], mine[b]);
            // The other lanes of a row differ in bits 0 and 3.
            squares += simd_shuffle_xor(squares, ushort(1));
            squares += simd_shuffle_xor(squares, ushort(8));
            const float scale = rsqrt(squares / float(C::HEAD_DIM) + C::EPS);
            device const E2* gain = (device const E2*)(q_gain + tile.column);
            for (uint b = 0; b < BLOCKS; ++b) mine[b] *= scale * float2(gain[b * 4]);
        }
        // Element `lane` of matrix `b` is at `b * LANES + lane`. With the queries in registers, next to the sums,
        // a chunk of 512 tokens with heads of 256 elements took 4.2 ms at best instead of 1.5.
        threadgroup float2* queries = (threadgroup float2*)shared + at.lane;
        device const float2* cos = (device const float2*)(cos_table + position * (C::HEAD_DIM / 2) + tile.column);
        device const float2* sin = (device const float2*)(sin_table + position * (C::HEAD_DIM / 2) + tile.column);
        for (uint b = 0; b < BLOCKS / 2; ++b) {
            const float2 c = cos_table == nullptr ? C::SCALE : cos[b * 4] * C::SCALE;
            const float2 s = cos_table == nullptr ? 0.0f : sin[b * 4] * C::SCALE;
            const float2 x = mine[b], y = mine[b + BLOCKS / 2];
            queries[b * LANES] = transposed(x * c - y * s, tile);
            queries[(b + BLOCKS / 2) * LANES] = transposed(y * c + x * s, tile);
        }

        // Positions of the two queries that this lane has scores of, and the tokens that any query needs.
        const uint2 asking = uint2(
            positions[min(first_row + tile.column, C::ROWS - 1)],
            positions[min(first_row + tile.column + 1, C::ROWS - 1)]
        );
        const uint2 oldest = select(uint2(0), asking + 1 - C::WINDOW, C::WINDOW != 0 && asking + 1 > C::WINDOW);
        const uint begin = simd_min(min(oldest.x, oldest.y));
        const uint end = simd_max(max(asking.x, asking.y)) + 1;

        simdgroup_float8x8 sums[BLOCKS];
        for (uint b = 0; b < BLOCKS; ++b) sums[b] = simdgroup_float8x8(0.0f);
        // A sink is the score of a token whose value is zero.
        const float sink = sinks == nullptr ? -INFINITY : float(sinks[head]);
        float2 largest = sink;
        float2 weight = sinks == nullptr || tile.row != 0 ? 0.0f : 1.0f;
        for (uint token = begin; token < end; token += 8) {
            const uint which = token + tile.row;
            const uint place = first_place + min(which, C::MAX_TOKENS - 1);
            const uint cached = place * CACHED + head / GROUP * C::HEAD_DIM + tile.column;
            simdgroup_float8x8 product = simdgroup_float8x8(0.0f);
            _Pragma("clang loop unroll(full)") for (uint b = 0; b < BLOCKS; ++b) {
                simdgroup_float8x8 keys, asked;
                elements(keys) = float2(*(device const E2*)(k_cache + cached + b * 8));
                elements(asked) = queries[b * LANES];
                simdgroup_multiply_accumulate(product, keys, asked, product);
            }
            const float2 scores = select(
                float2(-INFINITY), elements(product), which >= oldest && which <= asking
            );
            const float2 larger = max(largest, max_of_columns(scores));
            // Before the first token of a query, `largest` is minus infinity, and so is what it is compared
            // with if the query has no token here either.
            const float2 scale = select(exp(largest - larger), float2(0.0f), largest == -INFINITY);
            const float2 weights = select(exp(scores - larger), float2(0.0f), scores == -INFINITY);
            largest = larger;
            weight = weight * scale + weights;

            simdgroup_float8x8 by_query;
            elements(by_query) = transposed(weights, tile);
            // `scale` is per query, which is a row of the sums.
            const float row_scale = simd_shuffle(scale, lane_of(tile.row, tile.row))[tile.row & 1];
            _Pragma("clang loop unroll(full)") for (uint b = 0; b < BLOCKS; ++b) {
                simdgroup_float8x8 values;
                elements(values) = float2(*(device const E2*)(v_cache + cached + b * 8));
                elements(sums[b]) *= row_scale;
                simdgroup_multiply_accumulate(sums[b], by_query, values, sums[b]);
            }
        }

        weight = sum_of_columns(weight);
        const float total = simd_shuffle(weight, lane_of(tile.row, tile.row))[tile.row & 1];
        if (first_row + tile.row < C::ROWS) {
            FOR_ALL_CORES E2* to = (FOR_ALL_CORES E2*)(
                out + (row * C::HEADS + head) * C::HEAD_DIM + tile.column
            );
            for (uint b = 0; b < BLOCKS; ++b) to[b * 4] = E2(elements(sums[b]) / total);
        }
    }
}
