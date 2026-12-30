// The recurrence of a Gated DeltaNet, for one or more tokens of each of several sequences.
//
// Each head has a state, a matrix from keys to values. A token first scales it down, and then replaces what
// the state returns for the token's key by a mix of that and the token's value. What the state returns for
// the query is the result. So tokens come one after the other, but the rows of the state, one for each
// element of the value, are independent. That is why the third kernel, which needs whole heads, is separate.

/// The columns of queries, keys and values together, and those of a row of the projections.
template <typename C>
constexpr uint mixed_dim() { return (2 * C::KEY_HEADS + C::HEADS) * C::HEAD_DIM; }
template <typename C>
constexpr uint projected_dim() { return mixed_dim<C>() + 2 * C::HEADS; }

/// Whether token `t` repeats the one before it, only to fill up a chunk.
static inline bool is_copy(device const int* positions, uint t) {
    return t > 0 && positions[t] == positions[t - 1];
}

/// Convolves queries, keys and values with those of the last tokens, and normalizes queries and keys. A task
/// is one head of a sequence. It goes through all tokens, because it overwrites the history that they need.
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
    constexpr uint VECTORS = C::HEAD_DIM / (4 * LANES);
    constexpr uint HEADS = 2 * C::KEY_HEADS + C::HEADS;
    constexpr uint LAST = C::KERNEL - 1;
    for (uint task = at.first_task(); task < C::SEQUENCES * HEADS; task += at.next_task()) {
        const uint head = task % HEADS;
        const uint sequence = task / HEADS;
        FOR_ALL_CORES typename C::Element* past = history + sequence * LAST * mixed_dim<C>();

        // This lane has the columns `columns[i]` to `columns[i] + 3`.
        uint columns[VECTORS];
        float4 window[C::KERNEL][VECTORS], filter[C::KERNEL][VECTORS];
        for (uint i = 0; i < VECTORS; ++i) {
            columns[i] = head * C::HEAD_DIM + (i * LANES + at.lane) * 4;
            for (uint j = 0; j < C::KERNEL; ++j) {
                device const typename C::Element* of = conv + columns[i] * C::KERNEL + j;
                filter[j][i] = float4(of[0], of[C::KERNEL], of[2 * C::KERNEL], of[3 * C::KERNEL]);
            }
            for (uint j = 0; j < LAST; ++j) {
                window[j][i] = float4(*(FOR_ALL_CORES E*)(past + j * mixed_dim<C>() + columns[i]));
            }
        }
        for (uint t = 0; t < C::TOKENS; ++t) {
            const uint row = sequence * C::TOKENS + t;
            if (is_copy(positions + sequence * C::TOKENS, t)) continue;
            float4 x[VECTORS];
            float squares = 0.0f;
            for (uint i = 0; i < VECTORS; ++i) {
                window[LAST][i] = float4(*(device const E*)(projections + row * projected_dim<C>() + columns[i]));
                float4 sum = 0.0f;
                for (uint j = 0; j < C::KERNEL; ++j) {
                    if (j < LAST && positions[row] == 0) window[j][i] = 0.0f;
                    sum = fma(filter[j][i], window[j][i], sum);
                }
                for (uint j = 0; j < LAST; ++j) window[j][i] = window[j + 1][i];
                x[i] = silu(sum);
                squares += dot(x[i], x[i]);
            }
            float scale = 1.0f;
            if (head < 2 * C::KEY_HEADS) {
                scale = rsqrt(simd_sum(squares) + C::EPS);
                if (head < C::KEY_HEADS) scale *= rsqrt(float(C::HEAD_DIM));
            }
            for (uint i = 0; i < VECTORS; ++i) {
                *(FOR_ALL_CORES float4*)(mixed + row * mixed_dim<C>() + columns[i]) = x[i] * scale;
            }
        }
        for (uint i = 0; i < VECTORS; ++i) {
            for (uint j = 0; j < LAST; ++j) {
                *(FOR_ALL_CORES E*)(past + j * mixed_dim<C>() + columns[i]) = E(window[j][i]);
            }
        }
    }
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
    FOR_ALL_CORES float* read,
    Place at
) {
    constexpr uint VECTORS = C::HEAD_DIM / 16;
    constexpr uint PARTS = C::HEAD_DIM / 8;
    const uint part = at.lane % 4;
    for (uint task = at.first_task(); task < C::SEQUENCES * C::HEADS * PARTS; task += at.next_task()) {
        const uint element = task % PARTS * 8 + at.lane / 4;
        const uint head = task / PARTS % C::HEADS;
        const uint sequence = task / (PARTS * C::HEADS);
        const uint key_head = head / (C::HEADS / C::KEY_HEADS);
        FOR_ALL_CORES float4* mine = (FOR_ALL_CORES float4*)state
            + (((sequence * C::HEADS + head) * C::HEAD_DIM + element) * 4 + part) * VECTORS;
        float4 kept[VECTORS];
        for (uint i = 0; i < VECTORS; ++i) kept[i] = mine[i];
        const float rate = exp(float(decay_log[head]));
        float result = 0.0f;
        for (uint t = 0; t < C::TOKENS; ++t) {
            const uint row = sequence * C::TOKENS + t;
            if (!is_copy(positions + sequence * C::TOKENS, t)) {
                device const float* heads = mixed + row * mixed_dim<C>();
                device const float4* query = (device const float4*)(heads + key_head * C::HEAD_DIM) + part * VECTORS;
                device const float4* key = query + C::KEY_HEADS * C::HEAD_DIM / 4;
                const float value = heads[(2 * C::KEY_HEADS + head) * C::HEAD_DIM + element];
                device const typename C::Element* gates = projections + row * projected_dim<C>() + mixed_dim<C>();
                const float a = float(gates[C::HEADS + head]) + float(decay_bias[head]);
                const float log_of_sum = max(a, 0.0f) + log(1.0f + exp(-abs(a)));
                const float decay = positions[row] == 0 ? 0.0f : exp(-rate * log_of_sum);

                float before = 0.0f;
                for (uint i = 0; i < VECTORS; ++i) {
                    kept[i] *= decay;
                    before = add_products(before, kept[i], key[i]);
                }
                before += simd_shuffle_xor(before, ushort(1));
                before += simd_shuffle_xor(before, ushort(2));
                const float change = sigmoid(float(gates[head])) * (value - before);
                result = 0.0f;
                for (uint i = 0; i < VECTORS; ++i) {
                    kept[i] = fma(key[i], float4(change), kept[i]);
                    result = add_products(result, kept[i], query[i]);
                }
                result += simd_shuffle_xor(result, ushort(1));
                result += simd_shuffle_xor(result, ushort(2));
            }
            if (part == 0) read[(row * C::HEADS + head) * C::HEAD_DIM + element] = result;
        }
        for (uint i = 0; i < VECTORS; ++i) mine[i] = kept[i];
    }
}

/// Scales what each head has read to a root mean square of 1, and then by `gain`.
template <typename C>
static void normalize_heads(
    device const float* read, device const typename C::Element* gain, FOR_ALL_CORES typename C::Element* out, Place at
) {
    using E = vec<typename C::Element, 4>;
    constexpr uint VECTORS = C::HEAD_DIM / (4 * LANES);
    for (uint head = at.first_task(); head < C::SEQUENCES * C::TOKENS * C::HEADS; head += at.next_task()) {
        device const float4* x = (device const float4*)(read + head * C::HEAD_DIM) + at.lane;
        float squares = 0.0f;
        for (uint i = 0; i < VECTORS; ++i) squares += dot(x[i * LANES], x[i * LANES]);
        const float scale = rsqrt(simd_sum(squares) / float(C::HEAD_DIM) + C::EPS);
        for (uint i = 0; i < VECTORS; ++i) {
            const uint at_vector = i * LANES + at.lane;
            ((FOR_ALL_CORES E*)(out + head * C::HEAD_DIM))[at_vector] =
                E(x[i * LANES] * scale * float4(((device const E*)gain)[at_vector]));
        }
    }
}
