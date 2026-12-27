"""Elementwise functions that kernels and host code share.

Kernels compute in f32 and round where the graph stores a narrower value. The host reference
calls the same functions, so the two differ only in the order of floating-point reductions.
"""

from std.math import exp, max as math_max
from std.memory import bitcast


@inline(.always)
def widen(v: SIMD) -> SIMD[.float32, v.length]:
    """Returns the elements of `v` in f32, which holds them exactly.

    A bf16 is the upper half of the f32 with the same value. So two of them that share a 32-bit
    word need one shift and one mask. A cast gives the same numbers with a conversion instruction
    for each. On a B200 no difference in speed between the two could be shown.
    """
    comptime W = v.length
    comptime if v.dtype == .bfloat16 and W % 2 == 0:
        var words = bitcast[.uint32, W // 2](v)
        var wide = SIMD[.uint32, W](0)
        comptime for i in range(W // 2):
            wide[2 * i] = words[i] << 16
            wide[2 * i + 1] = words[i] & 0xFFFF0000
        return bitcast[.float32, W](wide)
    elif v.dtype == .bfloat16:
        return bitcast[.float32, W](bitcast[.uint16, W](v).cast[.uint32]() << 16)
    else:
        return v.cast[.float32]()


@inline(.always)
def round_to[dtype: DType, W: Int](v: SIMD[.float32, W]) -> SIMD[.float32, W]:
    """Rounds `v` to the nearest values of `dtype`, keeping them in f32."""
    return v.cast[dtype]().cast[.float32]()


@inline(.always)
def relu[W: Int](v: SIMD[.float32, W]) -> SIMD[.float32, W]:
    """`max(v, 0)`."""
    return math_max(v, SIMD[.float32, W](0.0))


@inline(.always)
def silu[W: Int](v: SIMD[.float32, W]) -> SIMD[.float32, W]:
    """`v * sigmoid(v)`. A large negative `v` divides by infinity and gives zero."""
    return v / (SIMD[.float32, W](1.0) + exp(-v))
