"""Elementwise functions that kernels and host code share."""

from std.math import exp, max as math_max


@always_inline
def round_to[dtype: DType, W: Int](v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
    """Rounds `v` to the nearest values of `dtype`, keeping them in f32."""
    return v.cast[dtype]().cast[DType.float32]()


@always_inline
def relu[W: Int](v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
    return math_max(v, SIMD[DType.float32, W](0.0))


@always_inline
def silu[W: Int](v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
    """`v * sigmoid(v)`. A large negative `v` divides by infinity and gives zero."""
    return v / (SIMD[DType.float32, W](1.0) + exp(-v))
