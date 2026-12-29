"""Decodes weights of 4 bits, the format MXFP4.

`compiler/mkgen/src/extract/mxfp4.rs` describes how they are stored. A code is a sign, two bits of
exponent and one of mantissa, and stands for one of

```text
code & 7     0    1    2    3    4    5    6    7
magnitude    0   0.5   1   1.5   2    3    4    6
```

These are also the first numbers that an f32 can hold, but for a factor: an f32 whose exponent and
highest bit of mantissa are `code & 7`, and whose other bits are zero, is the magnitude times
`2^-126`. The first two are subnormal, which NVIDIA GPUs multiply as fast as other numbers. So
decoding takes shifts and masks only, and `block_factors` puts the factor right, once for all 32
elements that share a scale.
"""

from std.memory import bitcast

comptime GROUP_STEPS = 128
"""Steps whose codes and scales are stored together."""

comptime WORD_STEPS = 8
"""Steps whose codes are in one word."""

comptime BLOCK_WORDS = 4
"""Words of codes that share a scale."""

comptime SCALE_WORD = GROUP_STEPS // WORD_STEPS
"""Which word of a group holds the scales."""

comptime _LHS_EXPONENT = 100
"""The left operand is multiplied by 2 to this power. Without it the products would be subnormal
too, and lose precision. It leaves room for elements up to `2^24`."""


@inline(.always)
def scaled_lhs(elems: SIMD[.float32, _]) -> SIMD[.float32, elems.length]:
    """Returns elements of the left operand as products with `decode_codes` need them."""
    return elems * bitcast[.float32](UInt32((127 + _LHS_EXPONENT) << 23))


@inline(.always)
def decode_codes[step: Int](words: SIMD[.uint32, _]) -> SIMD[.float32, words.length]:
    """Returns the weights of step `step` of each word, up to the factor of `block_factors`."""
    comptime SIGN = 0x80000000
    comptime MAGNITUDE = 7 << 22
    var signs = (words << UInt32(28 - 4 * step)) & SIGN
    comptime if 4 * step < 22:
        return bitcast[.float32, words.length](
            signs | ((words << UInt32(22 - 4 * step)) & MAGNITUDE)
        )
    else:
        return bitcast[.float32, words.length](
            signs | ((words >> UInt32(4 * step - 22)) & MAGNITUDE)
        )


@inline(.always)
def block_factors(words: SIMD[.uint32, _], block: Int) -> SIMD[.float32, words.length]:
    """Returns what the sums of products over block `block` of a group must be multiplied with.

    Args:
        words: The scales of the group. They are at most `2^101`, as `obelisk.mxfp4.pack` checks.
        block: Which 32 steps of the group.
    """
    var scales = (words >> UInt32(8 * block)) & 0xFF
    # 2^(s - 127) for the scale, 2^126 for the weights and 2^-100 for the left operand.
    return bitcast[.float32, words.length]((scales + UInt32(126 - _LHS_EXPONENT)) << 23)
