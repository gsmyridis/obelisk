// What all kernels use: how work is spread over SIMD groups, and loads, sums and rounding.
//
// The engine compiles these files, in the order of their names in `obelisk/metal/__init__.py`, and the emitted source
// as one. Emitted source only has what depends on the graph.

#include <metal_stdlib>
using namespace metal;

/// Threads of a SIMD group. Emitted loops rely on it, and the engine refuses a GPU where a kernel
/// gets another number.
constant constexpr uint LANES = 32;

/// Which part of a dispatch a thread computes.
struct Place {
    uint threadgroup_index;
    uint num_threadgroups;
    uint simdgroup;
    uint num_simdgroups;
    uint lane;

    /// Whether this SIMD group has nothing to do. The threadgroups of a megakernel have as many SIMD
    /// groups as the kernel that uses most, so other kernels have some left over. These still take part
    /// in every `threadgroup_barrier`.
    bool is_idle() const { return simdgroup >= num_simdgroups; }

    /// The first task of this SIMD group. Consecutive tasks go to different threadgroups, so that a
    /// kernel with few tasks still uses many cores.
    uint first_task() const {
        return is_idle() ? ~0u : simdgroup * num_threadgroups + threadgroup_index;
    }

    /// The distance between the tasks of this SIMD group.
    uint next_task() const { return num_simdgroups * num_threadgroups; }
};

/// The parameters of a kernel that `PLACE` is made of.
#define PLACE_PARAMS                                                                              \
    uint threadgroup_index [[threadgroup_position_in_grid]],                                      \
        uint num_threadgroups [[threadgroups_per_grid]],                                          \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                                        \
        uint num_simdgroups [[simdgroups_per_threadgroup]],                                       \
        uint lane [[thread_index_in_simdgroup]]

#define PLACE Place{threadgroup_index, num_threadgroups, simdgroup, num_simdgroups, lane}

/// What another core reads in a later stage of the same megakernel.
#define FOR_ALL_CORES coherent(device) device

// =======================================================================
// Elements
// =======================================================================

/// Element or vector `step` of a row, as `float`.
static inline float load1(device const bfloat* row, uint step) { return float(row[step]); }
static inline float load1(device const half* row, uint step) { return float(row[step]); }
static inline float load1(device const float* row, uint step) { return row[step]; }

static inline float4 load4(device const bfloat* row, uint step) {
    return float4(((device const bfloat4*)row)[step]);
}
static inline float4 load4(device const half* row, uint step) {
    return float4(((device const half4*)row)[step]);
}
static inline float4 load4(device const float* row, uint step) {
    return ((device const float4*)row)[step];
}

/// Rounds to the nearest number of type `T`, and to the even one of two.
template <typename T>
static inline float round_to(float x) { return float(T(x)); }
template <typename T>
static inline float2 round_to(float2 x) { return float2(vec<T, 2>(x)); }
template <typename T>
static inline float4 round_to(float4 x) { return float4(vec<T, 4>(x)); }

template <typename V>
static inline V relu(V x) { return max(x, V(0.0f)); }

template <typename V>
static inline V silu(V x) { return x / (V(1.0f) + exp(-x)); }

template <typename V>
static inline V sigmoid(V x) { return V(1.0f) / (V(1.0f) + exp(-x)); }

// =======================================================================
// Sums
// =======================================================================

/// `sum + a . b`. A chain of `fma` instead of `dot`, which may round in any way.
static inline float add_products(float sum, float a, float b) { return fma(a, b, sum); }
static inline float add_products(float sum, float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, sum))));
}

static inline float add_elements(float sum, float x) { return sum + x; }
static inline float add_elements(float sum, float4 x) { return sum + ((x.x + x.y) + (x.z + x.w)); }
