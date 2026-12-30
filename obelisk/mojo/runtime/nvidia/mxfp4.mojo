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

Two codes that follow each other lie 16 bits apart in a word. So one rotation and one mask decode both
into the halves of a register, as two numbers of bf16, or one of them into an f32. No arrangement
does that for all four pairs of a word, so the last pair takes two rotations.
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

comptime _ROTATIONS: Array[Int, WORD_STEPS // 2] = [0, 28, 22, 2]
"""By how much a word is rotated to the left for each pair of its steps, so that their bits are where
two numbers of bf16 have them. `_CODE_BITS` in `obelisk/mxfp4.py` is the other side of this."""

comptime _LHS_EXPONENT = 60
"""The left operand is multiplied by 2 to this power. Without it the products would be subnormal
too, and lose precision. The scales of the weights are then multiplied by the inverse. `obelisk.mxfp4`
accepts scales from `2^-65` to `2^61`, which are those for which neither a factor overflows nor a
number of `decode_pair`, once multiplied by it, is subnormal. Elements may be up to `2^67`."""

comptime _FACTOR_EXPONENT = UInt32(126 - _LHS_EXPONENT)
"""What to add to a scale for the exponent of a factor: 2^126 for the weights, and the inverse of what
the left operand is multiplied by."""


@inline(.always)
def scaled_lhs(elems: SIMD[.float32, _]) -> SIMD[.float32, elems.length]:
    """Returns elements of the left operand as products with `decode_codes` need them."""
    return elems * bitcast[.float32](UInt32((127 + _LHS_EXPONENT) << 23))


@inline(.always)
def _decode[
    pair: Int, half_mask: UInt32, swap: Int
](words: SIMD[.uint32, _]) -> SIMD[.uint32, words.length]:
    """Moves the bits of the steps `2 * pair` and `2 * pair + 1` of each word to where the lower and
    the upper bf16 of a register have them, or the other way around if `swap` is 16 and not 0. Keeps
    the halves in `half_mask`."""
    comptime CODES: UInt32 = 0x81C081C0 & half_mask
    """The sign, two bits of exponent and one of mantissa of each number."""
    comptime rotation = (materialize[_ROTATIONS]()[pair] + swap) % 32
    var rotated = rotate_bits_left[rotation](words)
    comptime if pair == 3:
        comptime HIGH_EXPONENTS: UInt32 = 0x01000100
        rotated = (rotated & ~HIGH_EXPONENTS) | (
            rotate_bits_left[10 + swap](words) & HIGH_EXPONENTS
        )
    return rotated & CODES


@inline(.always)
def decode_codes[step: Int](words: SIMD[.uint32, _]) -> SIMD[.float32, words.length]:
    """Returns the weights of step `step` of each word, up to the factor of `block_factors`."""
    # An f32 has the bits of the upper bf16 of its register.
    comptime swap = 16 if step % 2 == 0 else 0
    return bitcast[.float32, words.length](_decode[step // 2, 0xFFFF0000, swap](words))


@inline(.always)
def decode_pair[pair: Int](word: UInt32) -> SIMD[.bfloat16, 2]:
    """Returns the weights of the steps `2 * pair` and `2 * pair + 1` of a word, up to a factor.

    They may be subnormal, and PTX does not say what tensor cores do with those. Multiplied by
    `pair_factors` they are not.
    """
    return bitcast[.bfloat16, 2](_decode[pair, 0xFFFFFFFF, 0](word))


@inline(.always)
def block_factors(words: SIMD[.uint32, _], block: Int) -> SIMD[.float32, words.length]:
    """Returns what the sums of products over block `block` of a group must be multiplied with.

    Args:
        words: The scales of the group.
        block: Which 32 steps of the group.
    """
    var scales = (words >> UInt32(8 * block)) & 0xFF
    return bitcast[.float32, words.length]((scales + _FACTOR_EXPONENT) << 23)


@inline(.always)
def pair_factors[block: Int](words: SIMD[.uint32, _]) -> SIMD[.uint32, words.length]:
    """Returns the numbers of `block_factors` in bf16, each twice in a register."""
    var scales = (words >> UInt32(8 * block)) & 0xFF
    return (scales + _FACTOR_EXPONENT) * 0x00800080
