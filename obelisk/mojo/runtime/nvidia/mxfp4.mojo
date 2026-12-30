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
decoding only has to move bits, and `block_factors` puts the factor right, once for all 32 elements
that share a scale.

The codes of a word are arranged so that few instructions move them. For six of the eight, one
rotation brings all four bits to their places in the f32. No arrangement does that for more, so the
other two take two rotations each.
"""

from std.bit import rotate_bits_left
from std.memory import bitcast

comptime GROUP_STEPS = 128
"""Steps whose codes and scales are stored together."""

comptime WORD_STEPS = 8
"""Steps whose codes are in one word."""

comptime BLOCK_WORDS = 4
"""Words of codes that share a scale."""

comptime SCALE_WORD = GROUP_STEPS // WORD_STEPS
"""Which word of a group holds the scales."""

comptime _ROTATIONS: Array[Int, WORD_STEPS] = [0, 28, 22, 18, 12, 6, 16, 2]
"""By how much a word is rotated to the left for each of its steps. `_CODE_BITS` in
`obelisk/mxfp4.py` is the other side of this."""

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
    comptime CODE = 0x81C00000
    """The sign, two bits of exponent and one of mantissa of an f32."""
    comptime rotation = materialize[_ROTATIONS]()[step]
    comptime if step == 6:
        comptime MANTISSA = 0x00400000
        return bitcast[.float32, words.length](
            (rotate_bits_left[rotation](words) & (CODE - MANTISSA))
            | (rotate_bits_left[8](words) & MANTISSA)
        )
    elif step == 7:
        comptime HIGH_EXPONENT = 0x01000000
        return bitcast[.float32, words.length](
            (rotate_bits_left[rotation](words) & (CODE - HIGH_EXPONENT))
            | (rotate_bits_left[26](words) & HIGH_EXPONENT)
        )
    else:
        return bitcast[.float32, words.length](rotate_bits_left[rotation](words) & CODE)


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
