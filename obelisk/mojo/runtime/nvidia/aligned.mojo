"""Vector loads and stores of global memory at the alignment of the whole vector.

A pointer to a scalar only promises the alignment of the scalar, and the compiler may then
split a vector access into one access per element. These accesses promise more: the address
must be a multiple of the vector's size, or the access faults.

Kernels take `MutPointer` even for what they only read. Mojo marks loads through an `ImmPointer`
as invariant, which lets the compiler move them across the wait on the Event that says the data
is there.
"""

from std.sys import size_of
from max.gpu.memory import AddressSpace


@inline(.always)
def load_aligned[
    dtype: DType, //, width: Int
](ptr: MutPointer[Scalar[dtype], _, address_space=_], at: Int) -> SIMD[dtype, width]:
    """Loads `width` elements from element `at` of `ptr`."""
    comptime align = min(width * size_of[dtype](), 16)
    return ptr.unsafe_load[width=width, alignment=align](at)


@inline(.always)
def store_aligned[
    dtype: DType, //, width: Int
](ptr: MutPointer[Scalar[dtype], _, address_space=_], at: Int, value: SIMD[dtype, width],):
    """Stores `value` from element `at` of `ptr` on."""
    comptime align = min(width * size_of[dtype](), 16)
    ptr.unsafe_store[width=width, alignment=align](at, value)
