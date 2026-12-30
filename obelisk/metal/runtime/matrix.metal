// Products of 8 x 8 matrices, whose elements the lanes of a SIMD group share: `Tile`.
//
// Apple GPUs multiply such matrices with an instruction in which each lane reads what others hold. So a
// weight that is decoded by one lane is multiplied with eight rows.

/// Which elements of an 8 x 8 matrix a lane has: `column` and the one after it, of `row`. The Metal
/// specification does not say this. It is what all Apple GPUs so far do, and MLX relies on it too:
/// https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/mma.h
struct Tile {
    ushort row;
    ushort column;

    explicit Tile(uint lane)
        : row(((lane / 4) & 4) + (lane / 2) % 4), column(((lane / 4) & 2) * 2 + lane % 2 * 2) {}
};

/// The two elements of a matrix that this lane has.
static inline thread float2& elements(thread simdgroup_float8x8& matrix) {
    return reinterpret_cast<thread float2&>(matrix.thread_elements());
}

/// `sum += a * b`, for matrices of which this lane has the elements `a` and `b`.
static inline void add_product(thread simdgroup_float8x8& sum, float2 a, float2 b) {
    simdgroup_float8x8 lhs, rhs;
    reinterpret_cast<thread float2&>(lhs.thread_elements()) = a;
    reinterpret_cast<thread float2&>(rhs.thread_elements()) = b;
    simdgroup_multiply_accumulate(sum, lhs, rhs, sum);
}

/// The largest of the 8 elements in each of the two columns that this lane has. Lanes that differ in bits
/// 1, 2 and 4 have the other rows, as `Tile` says.
static inline float2 max_of_columns(float2 x) {
    x = max(x, simd_shuffle_xor(x, ushort(2)));
    x = max(x, simd_shuffle_xor(x, ushort(4)));
    return max(x, simd_shuffle_xor(x, ushort(16)));
}

/// The sum of the elements in each of the two columns that this lane has.
static inline float2 sum_of_columns(float2 x) {
    x += simd_shuffle_xor(x, ushort(2));
    x += simd_shuffle_xor(x, ushort(4));
    return x + simd_shuffle_xor(x, ushort(16));
}

/// The sum of 64 elements.
template <typename E>
static inline float total_of_64(device const E* x) {
    float4 total = 0.0f;
    for (uint i = 0; i < 16; ++i) total += float4(((device const vec<E, 4>*)x)[i]);
    return total.x + total.y + total.z + total.w;
}

// Readers of 64 consecutive weights of one output.
//
// Products are made with the codes, and scales and offsets are applied to their sums:
// `sum of (scale * code + offset) * x = scale * (sum of code * x) + offset * (sum of x)`. That leaves the
// 32-bit arithmetic of a lane to the products.
//
// `pair(part, column)` are the codes of weights `8 * part + column` and the one after it, for an even
// `column` below 8. `add_to(sum, product, inputs, at)` adds the products with the weights of scale `at`, where
// `inputs` is the sum of what they were multiplied with.

struct Affine4Block {
    uint4 codes[2];
    float scale, offset;

    void load(device const uint* row, uint blocks, uint block) {
        for (uint i = 0; i < 2; ++i) codes[i] = packed_codes(row, block * 2 + i);
        scale = affine4_scale(row, blocks, block * 2);
        offset = affine4_offset(row, blocks, block * 2);
    }
    float2 pair(uint part, ushort column) const {
        const ushort two = ushort(extract_bits(codes[part / 4][part % 4], column * 4, 8));
        const ushort2 integers = ushort2(two << 6, two << 2) & ushort2(0x03C0);
        return float2(as_type<half2>(integers));
    }
    void add_to(thread simdgroup_float8x8& sum, thread simdgroup_float8x8& product, float2 inputs, uint) const {
        elements(sum) = fma(elements(product), scale, fma(inputs, offset, elements(sum)));
    }
};

struct Mxfp4Block {
    uint4 codes[2];
    float scale[2];

    void load(device const uint* row, uint blocks, uint block) {
        for (uint i = 0; i < 2; ++i) {
            codes[i] = packed_codes(row, block * 2 + i);
            scale[i] = mxfp4_scale(row, blocks, block * 2 + i);
        }
    }
    float2 pair(uint part, ushort column) const {
        const ushort two = ushort(extract_bits(codes[part / 4][part % 4], column * 4, 8));
        const ushort2 magnitudes = ushort2(two << 9, two << 5) & ushort2(0x0E00);
        const ushort2 signs = ushort2(two << 12, two << 8) & ushort2(0x8000);
        return float2(as_type<half2>(magnitudes | signs));
    }
    void add_to(thread simdgroup_float8x8& sum, thread simdgroup_float8x8& product, float2, uint at) const {
        elements(sum) = fma(elements(product), scale[at], elements(sum));
    }
};

/// Weights that were unpacked into threadgroup memory. The 8 rows of a tile are in 8 consecutive blocks.
struct UnpackedBlock {
    threadgroup const float* weights;

    float2 pair(uint part, ushort column) const {
        return *(threadgroup const float2*)(weights + part * 8 + column);
    }
};

/// Weights that are stored as numbers, which are read when they are needed.
template <typename E>
struct DenseBlock {
    device const E* weights;

    void load(device const E* row, uint block) { weights = row + block * 64; }
    float2 pair(uint part, ushort column) const {
        return float2(*(device const vec<E, 2>*)(weights + part * 8 + column));
    }
};
