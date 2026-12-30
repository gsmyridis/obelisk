// The recurrence of a Gated DeltaNet, or of a gated DeltaProduct, for one or more tokens of each of several
// sequences.
//
// Each head has a state, a matrix from keys to values. A token first scales it down. Then each of its updates
// replaces what the state returns for a key by a mix of that and a value. What the state returns for the query
// is the result. So updates come one after the other, but the rows of the state, one for each element of the
// value, are independent.

/// The columns of the query and the keys, those of the values too, and those of a row of the projections.
template <typename C>
constexpr uint keys_dim() { return (C::UPDATES + 1) * C::KEY_HEADS * C::KEY_DIM; }
template <typename C>
constexpr uint mixed_dim() { return keys_dim<C>() + C::UPDATES * C::HEADS * C::VALUE_DIM; }
template <typename C>
constexpr uint projected_dim() { return mixed_dim<C>() + (C::UPDATES + 1) * C::HEADS; }

/// Whether token `t` repeats the one before it, only to fill up a chunk.
static inline bool is_copy(device const int* positions, uint t) {
    return t > 0 && positions[t] == positions[t - 1];
}

/// Convolves queries, keys and values with those of the last tokens, and normalizes queries and keys. A task
/// is a block of columns of a sequence, 4 in each lane. It goes through all tokens, because it overwrites the
/// history that they need.
template <typename C>
static void mix_tokens(
    device const typename C::Element* projections,
    device const typename C::Element* conv,
    device const int* positions,
    FOR_ALL_CORES typename C::Element* history,
    FOR_ALL_CORES float* mixed,
    Place at
) {
    using E = vec<typename C::Element, 4>;
    constexpr uint BLOCK = 4 * LANES;
    constexpr uint BLOCKS = mixed_dim<C>() / BLOCK;
    constexpr uint LAST = C::KERNEL - 1;
    const uint head = at.lane * 4 / C::KEY_DIM;
    for (uint task = at.first_task(); task < C::SEQUENCES * BLOCKS; task += at.next_task()) {
        const uint sequence = task / BLOCKS;
        const uint column = task % BLOCKS * BLOCK + at.lane * 4;
        FOR_ALL_CORES typename C::Element* past = history + sequence * LAST * mixed_dim<C>() + column;

        float4 window[C::KERNEL], filter[C::KERNEL];
        for (uint j = 0; j < C::KERNEL; ++j) {
            device const typename C::Element* of = conv + column * C::KERNEL + j;
            filter[j] = float4(of[0], of[C::KERNEL], of[2 * C::KERNEL], of[3 * C::KERNEL]);
        }
        for (uint j = 0; j < LAST; ++j) window[j] = float4(*(FOR_ALL_CORES E*)(past + j * mixed_dim<C>()));
        for (uint t = 0; t < C::TOKENS; ++t) {
            const uint row = sequence * C::TOKENS + t;
            if (is_copy(positions + sequence * C::TOKENS, t)) continue;
            window[LAST] = float4(*(device const E*)(projections + row * projected_dim<C>() + column));
            float4 sum = 0.0f;
            for (uint j = 0; j < C::KERNEL; ++j) {
                if (j < LAST && positions[row] == 0) window[j] = 0.0f;
                sum = fma(filter[j], window[j], sum);
            }
            for (uint j = 0; j < LAST; ++j) window[j] = window[j + 1];
            float4 x = silu(sum);
            if (column < keys_dim<C>()) {
                // A block has several heads if they are smaller than it.
                float squares = 0.0f;
                for (uint h = 0; h < BLOCK / C::KEY_DIM; ++h) {
                    const float of_head = simd_sum(h == head ? dot(x, x) : 0.0f);
                    if (h == head) squares = of_head;
                }
                x *= rsqrt(squares + C::EPS);
                if (column < C::KEY_HEADS * C::KEY_DIM) x *= rsqrt(float(C::KEY_DIM));
            }
            *(FOR_ALL_CORES float4*)(mixed + row * mixed_dim<C>() + column) = x;
        }
        for (uint j = 0; j < LAST; ++j) *(FOR_ALL_CORES E*)(past + j * mixed_dim<C>()) = E(window[j]);
    }
}

/// The sum of `x` over 4 consecutive lanes.
static inline float sum_of_4(float x) {
    x += simd_shuffle_xor(x, ushort(1));
    return x + simd_shuffle_xor(x, ushort(2));
}

/// Updates the state, and reads from it. A task is 8 rows of a head's state, each in 4 lanes, which keep them
/// in registers for all tokens.
template <typename C>
static void update_state(
    device const typename C::Element* projections,
    device const float* mixed,
    device const typename C::Element* decay_log,
    device const typename C::Element* decay_bias,
    device const int* positions,
    FOR_ALL_CORES float* state,
    FOR_ALL_CORES typename C::Element* out,
    Place at
) {
    constexpr uint VECTORS = C::KEY_DIM / 16;
    constexpr uint PARTS = C::VALUE_DIM / 8;
    // Floats from the keys of one update to those of the next.
    constexpr uint KEYS = C::KEY_HEADS * C::KEY_DIM;
    const uint part = at.lane % 4;
    for (uint task = at.first_task(); task < C::SEQUENCES * C::HEADS * PARTS; task += at.next_task()) {
        const uint element = task % PARTS * 8 + at.lane / 4;
        const uint head = task / PARTS % C::HEADS;
        const uint sequence = task / (PARTS * C::HEADS);
        const uint key_head = head / (C::HEADS / C::KEY_HEADS);
        FOR_ALL_CORES float4* mine = (FOR_ALL_CORES float4*)state
            + (((sequence * C::HEADS + head) * C::VALUE_DIM + element) * 4 + part) * VECTORS;
        float4 kept[VECTORS];
        for (uint i = 0; i < VECTORS; ++i) kept[i] = mine[i];
        const float rate = exp(float(decay_log[head]));
        float result = 0.0f;
        for (uint t = 0; t < C::TOKENS; ++t) {
            const uint row = sequence * C::TOKENS + t;
            if (!is_copy(positions + sequence * C::TOKENS, t)) {
                device const float* heads = mixed + row * mixed_dim<C>();
                device const float4* query = (device const float4*)(heads + key_head * C::KEY_DIM) + part * VECTORS;
                device const float* values = heads + keys_dim<C>() + head * C::VALUE_DIM + element;
                device const typename C::Element* gates = projections + row * projected_dim<C>() + mixed_dim<C>() + head;
                const float a = float(gates[C::UPDATES * C::HEADS]) + float(decay_bias[head]);
                const float log_of_sum = max(a, 0.0f) + log(1.0f + exp(-abs(a)));
                const float decay = positions[row] == 0 ? 0.0f : exp(-rate * log_of_sum);

                for (uint i = 0; i < VECTORS; ++i) kept[i] *= decay;
                _Pragma("clang loop unroll(full)") for (uint m = 0; m < C::UPDATES; ++m) {
                    device const float4* key = query + (m + 1) * KEYS / 4;
                    float before = 0.0f;
                    for (uint i = 0; i < VECTORS; ++i) before = add_products(before, kept[i], key[i]);
                    const float value = values[m * C::HEADS * C::VALUE_DIM];
                    const float change = sigmoid(float(gates[m * C::HEADS])) * (value - sum_of_4(before));
                    for (uint i = 0; i < VECTORS; ++i) kept[i] = fma(key[i], float4(change), kept[i]);
                }
                result = 0.0f;
                for (uint i = 0; i < VECTORS; ++i) result = add_products(result, kept[i], query[i]);
                result = sum_of_4(result);
            }
            if (part == 0) {
                out[(row * C::HEADS + head) * C::VALUE_DIM + element] = typename C::Element(result);
            }
        }
        for (uint i = 0; i < VECTORS; ++i) mine[i] = kept[i];
    }
}
