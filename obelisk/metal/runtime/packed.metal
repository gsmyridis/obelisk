// Weights of 4 bits.
//
// A row has the weights of one output, in blocks of 32 along the inputs:
//
//     word 0..4       the codes of weights 0..32, four bits each, the first in the lowest bits
//     word 4..8       the codes of weights 32..64
//     ...
//     word 4 * blocks what the format says about each block, padded to whole vectors of 4 words
//
// So a lane reads all codes of a block with one load of 16 bytes, and 32 lanes read a contiguous 512.
// `obelisk/metal/storage.py` writes rows.
//
// Both formats are decoded by moving the bits of a code to where an f16 has them, times a power of
// two that is part of the scale. Some of these f16 are subnormal. Apple GPUs keep those, unlike
// subnormal f32, which they flush to zero.

/// The codes of a block.
static inline uint4 packed_codes(device const uint* row, uint block) {
    return ((device const uint4*)row)[block];
}

/// The four codes `4 * part` to `4 * part + 3` of a block, in the lowest 16 bits.
static inline ushort packed_part(uint4 codes, uint part) {
    return as_type<ushort2>(codes[part / 2])[part % 2];
}

// MXFP4: a code is a sign, two bits of exponent and one of mantissa, and a block has a byte for its
// scale. An f16 whose exponent and highest bit of mantissa are those of the code, and whose other bits
// are zero, is its value times 2^-14.

/// Words of a row of `blocks` blocks.
static constexpr uint mxfp4_row_words(uint blocks) { return blocks * 4 + (blocks + 15) / 16 * 4; }

/// What the sum of products over a block is multiplied with: 2^(s - 127) for the scale byte `s`, and
/// 2^14 for `decode_mxfp4`. `obelisk.mxfp4.pack` checks that `s` is at most 188, so this is finite.
static inline float mxfp4_scale(device const uint* row, uint blocks, uint block) {
    const uint scale = ((device const uchar*)(row + blocks * 4))[block];
    return as_type<float>((scale + 14u) << 23);
}

/// The weights `4 * part` to `4 * part + 3` of a block, times 2^-14.
static inline float4 decode_mxfp4(uint4 codes, uint part) {
    const ushort four = packed_part(codes, part);
    const ushort4 magnitudes = ushort4(four << 9, four << 5, four << 1, four >> 3);
    const ushort4 signs = ushort4(four << 12, four << 8, four << 4, four);
    return float4(as_type<half4>((magnitudes & ushort4(0x0E00)) | (signs & ushort4(0x8000))));
}

// Affine: a code is an integer q for the weight scale * q + offset, and two blocks have a word with
// both as bf16, the scale in its lower half. So a sum of products over a block is the scale times that
// with the integers, plus the offset times the sum of the other factors, which all outputs share.
//
// The subnormal f16 with the bits q << 6 is q times 2^-18.

/// Words of a row of `blocks` blocks.
static constexpr uint affine4_row_words(uint blocks) { return blocks * 4 + (blocks + 7) / 8 * 4; }

/// The scale of a block, times 2^18 for `decode_affine4`.
static inline float affine4_scale(device const uint* row, uint blocks, uint block) {
    return float(((device const bfloat2*)(row + blocks * 4))[block / 2].x) * 0x1p18f;
}

/// The offset of a block.
static inline float affine4_offset(device const uint* row, uint blocks, uint block) {
    return float(((device const bfloat2*)(row + blocks * 4))[block / 2].y);
}

/// The integers `4 * part` to `4 * part + 3` of a block, times 2^-18.
static inline float4 decode_affine4(uint4 codes, uint part) {
    const ushort four = packed_part(codes, part);
    const ushort4 integers = ushort4(four << 6, four << 2, four >> 2, four >> 6);
    return float4(as_type<half4>(integers & ushort4(0x03C0)));
}

// Readers of a block of weights of one output, for a lane that adds up products with it.
//
// `part(i)` are the codes of 4 weights. `add_to(sum, products, inputs)` adds the sum of their products to
// that of the weights, where `inputs` is the sum of what they were multiplied with.

struct Affine4Weights {
    uint4 codes;
    float scale, offset;

    void load(device const uint* row, uint blocks, uint block) {
        codes = packed_codes(row, block);
        scale = affine4_scale(row, blocks, block);
        offset = affine4_offset(row, blocks, block);
    }
    float4 part(uint i) const { return decode_affine4(codes, i); }
    void add_to(thread float& sum, float products, float inputs) const {
        sum = fma(products, scale, fma(inputs, offset, sum));
    }
};

struct Mxfp4Weights {
    uint4 codes;
    float scale;

    void load(device const uint* row, uint blocks, uint block) {
        codes = packed_codes(row, block);
        scale = mxfp4_scale(row, blocks, block);
    }
    float4 part(uint i) const { return decode_mxfp4(codes, i); }
    void add_to(thread float& sum, float products, float) const { sum = fma(products, scale, sum); }
};

// `unpack_<format>` writes the 8 weights of a word, which is `word` words of codes behind the begin of its row.

static inline void unpack_affine4(threadgroup float* to, device const uint* row, uint blocks, uint word) {
    const uint4 codes = uint4(row[word]);
    const float scale = affine4_scale(row, blocks, word / 4), offset = affine4_offset(row, blocks, word / 4);
    *(threadgroup float4*)to = fma(decode_affine4(codes, 0), scale, offset);
    *(threadgroup float4*)(to + 4) = fma(decode_affine4(codes, 1), scale, offset);
}

static inline void unpack_mxfp4(threadgroup float* to, device const uint* row, uint blocks, uint word) {
    const uint4 codes = uint4(row[word]);
    const float scale = mxfp4_scale(row, blocks, word / 4);
    *(threadgroup float4*)to = decode_mxfp4(codes, 0) * scale;
    *(threadgroup float4*)(to + 4) = decode_mxfp4(codes, 1) * scale;
}
