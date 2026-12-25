"""Obelisk Hopper (`sm_90a`) Megakernel Runtime Primitives.

Target-locked Mojo building blocks consumed by `mkgen`-emitted megakernels:
  - Cross-SM Event synchronization (`atom.add.release.gpu` / `ld.acquire.gpu`)
  - Grouped-M L2-aware 2D grid rasterization (`swizzle_grid_2d`)
  - Hopper `m64nNk16` WGMMA register-fragment mapping (`wgmma_fragment_coord`)
  - Row sums of the left operand, computed while the WGMMAs run (`half_row_offset`)
  - Scalar functions shared by kernels and host code (`relu`, `silu`, `round_to`)
  - Static PTX audit helper (`audit_ptx`) for emit-only `sm_90a` verification
  - Host-side launch checks and CPU reference helpers for the emitted harness
"""

from std.math import exp, isfinite, max as math_max, sqrt
from std.random import random_float64
from std.sys._assembly import inlined_assembly
from max.gpu.host import DeviceBuffer
from max.gpu.primitives import warp
from max.gpu.sync import cp_async_bulk_wait_group


# =======================================================================
# Cross-SM Event Synchronization (MPK tGraph / Obelisk mkt.event_*)
# =======================================================================


@always_inline
def wait_store_visible():
    """Blocks until this thread's committed TMA stores have reached global memory.

    `wait_group.read` only retires the shared-memory *source* reads, so signalling
    an Event after it would let a consumer load stale data. The proxy fence orders
    the async-proxy writes ahead of the generic-proxy release that follows.
    """
    cp_async_bulk_wait_group[0, read=False]()
    fence_async_global()


@always_inline
def fence_async_global():
    """Orders generic-proxy and async-proxy (TMA) accesses to global memory."""
    inlined_assembly[
        "fence.proxy.async.global;",
        NoneType,
        constraints="",
        has_side_effect=True,
    ]()


@always_inline
def event_signal_release(
    ev_ptr: MutPointer[UInt32, MutAnyOrigin], idx: Int
):
    """Releases prior GPU-scope stores and atomically increments `ev_ptr[idx]`."""
    var slot = ev_ptr.unsafe_offset(idx)
    _ = inlined_assembly[
        "atom.add.release.gpu.u32 $0, [$1], $2;",
        UInt32,
        constraints="=r,l,r",
        has_side_effect=True,
    ](slot, UInt32(1))


@always_inline
def event_wait_acquire(
    ev_ptr: MutPointer[UInt32, MutAnyOrigin], idx: Int, trigger: UInt32
):
    """Acquire-spins until `ev_ptr[idx] >= trigger`, then orders later TMA loads after it."""
    var slot = ev_ptr.unsafe_offset(idx)
    while True:
        var val = inlined_assembly[
            "ld.acquire.gpu.u32 $0, [$1];",
            UInt32,
            constraints="=r,l",
            has_side_effect=True,
        ](slot)
        if val >= trigger:
            break
    fence_async_global()


@always_inline
def dim_trigger_with_tail[
    interior: UInt32, tail: UInt32
](coord: Int, bound: Int) -> UInt32:
    """Returns `tail` on the final Event coordinate `bound - 1`, else `interior`."""
    if coord == bound - 1:
        return tail
    return interior


# =======================================================================
# L2-Aware 2D Tile Rasterization (Grouped-M Swizzle)
# =======================================================================


@always_inline
def swizzle_grid_2d[
    group_m: Int
](task_idx: Int, grid_m: Int, grid_n: Int) -> Tuple[Int, Int]:
    """Maps linear `task_idx` to `(ti, tj)` in grouped-M order for L2 reuse."""
    var num_in_group = group_m * grid_n
    var group_id = task_idx // num_in_group
    var first_m = group_id * group_m
    var rem_m = grid_m - first_m
    var cur_group_m = group_m if rem_m >= group_m else rem_m
    var in_group = task_idx - group_id * num_in_group
    var ti = first_m + (in_group % cur_group_m)
    var tj = in_group // cur_group_m
    return (ti, tj)


# =======================================================================
# Scalar Functions (kernels and host)
# =======================================================================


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


# =======================================================================
# Hopper WGMMA (m64nNk16 f32) Register Fragments
# =======================================================================


@always_inline
def wgmma_fragment_coord[
    frag: Int
](m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Tuple[Int, Int]:
    """Row and column, within the `[BM, BN]` tile, of accumulator register `frag`.

    The PTX ISA gives lane `4 g + p` of a warp the columns `8 c + 2 p + {0, 1}` of rows `g`
    and `g + 8`; `frag` counts those four values first, then the column chunks `c`.
    """
    comptime col = (frag // 4) * 8 + (frag & 1)
    comptime row_in_warp = ((frag >> 1) & 1) * 8
    var lane = tid_in_wg & 31
    var row_base = (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 5) * 16
    return (row_base + (lane >> 2) + row_in_warp, col + (lane & 3) * 2)


# =======================================================================
# Row Sums of the Left Operand
#
# While the WGMMAs run, the same threads sum `f(A[m, :])`. Each warp covers the 16 rows whose
# products it holds, two lanes per row, so the result only ever has to move within the warp.
# =======================================================================


@always_inline
def row_sum_row(m_iter: Int, num_wgs: Int, wg_idx: Int, tid_in_wg: Int) -> Int:
    """The row of the tile that this thread sums half of."""
    return (m_iter * num_wgs + wg_idx) * 64 + (tid_in_wg >> 1)


@always_inline
def half_row_offset[
    BM: Int, panel_elems: Int, vec: Int
](row: Int, tid_in_wg: Int) -> Int:
    """Element offset of the `vec`-th 16-byte vector of this thread's half of `row`.

    A K-major page is a stack of 128-byte wide panels of `BM` rows. `SWIZZLE_128B` only
    permutes 16-byte chunks within a panel row, which leaves the sum over the row unchanged,
    so the page is read as if it were not swizzled.
    """
    comptime panel = vec // 4
    comptime in_half = (vec % 4) * (panel_elems // 8)
    return (panel * BM + row) * panel_elems + (tid_in_wg & 1) * (panel_elems // 2) + in_half


@always_inline
def row_sum_lane(row_in_warp: Int) -> Int:
    """A lane that holds the sum of the warp's row `row_in_warp` once both halves are added."""
    return 2 * row_in_warp


@always_inline
def share_row_sum(half: Float32, tid_in_wg: Int) -> SIMD[DType.float32, 2]:
    """Adds the two halves of each row and returns the sums of the two rows this thread
    holds products for (see `wgmma_fragment_coord`)."""
    var full = half + warp.shuffle_xor(half, UInt32(1))
    var row = (tid_in_wg & 31) >> 2
    return SIMD[DType.float32, 2](
        warp.shuffle_idx(full, UInt32(row_sum_lane(row))),
        warp.shuffle_idx(full, UInt32(row_sum_lane(row + 8))),
    )


# =======================================================================
# Emit-Only Hopper PTX Resource & Instruction Audit
# =======================================================================


def count_substring(haystack: String, needle: StaticString) -> Int:
    """Counts non-overlapping occurrences of `needle` in `haystack`."""
    var h_len = haystack.byte_length()
    var n_str = String(needle)
    var n_len = n_str.byte_length()
    if n_len == 0 or n_len > h_len:
        return 0
    var count = 0
    var i = 0
    while i <= h_len - n_len:
        var matched = True
        for j in range(n_len):
            if haystack.as_bytes()[i + j] != n_str.as_bytes()[j]:
                matched = False
                break
        if matched:
            count += 1
            i += n_len
        else:
            i += 1
    return count


def audit_ptx(
    name: StaticString,
    asm: String,
    expect_events: Bool,
) raises:
    """Validates Hopper (`sm_90a`) PTX instructions and checks for accumulator spills."""
    var has_target = ".target sm_90a" in asm
    var n_wgmma = count_substring(asm, "wgmma.mma_async")
    var n_tma_load = count_substring(asm, "cp.async.bulk.tensor.2d.shared")
    var n_tma_store = count_substring(asm, "cp.async.bulk.tensor.2d.global")
    var n_mbar = count_substring(asm, "mbarrier.arrive.expect_tx")
    var n_reg_alloc = count_substring(asm, "setmaxnreg.inc")
    var n_reg_dealloc = count_substring(asm, "setmaxnreg.dec")
    var n_atom_rel = count_substring(asm, "atom.add.release.gpu.u32")
    var n_ld_acq = count_substring(asm, "ld.acquire.gpu.u32")
    var n_store_wait_all = count_substring(asm, "cp.async.bulk.wait_group \t0")
    var n_stack_ptrs = count_substring(asm, "cvta.local")
    var n_f32_spills = count_substring(asm, "st.local.f32") + count_substring(asm, "ld.local.f32")

    print("=== PTX Audit:", name, "===")
    print("  ptx_bytes          :", asm.byte_length())
    print("  target_sm_90a      :", has_target)
    print("  wgmma.mma_async    :", n_wgmma)
    print("  tma_loads          :", n_tma_load)
    print("  tma_stores         :", n_tma_store)
    print("  mbarrier_tx        :", n_mbar)
    print("  setmaxnreg (inc/dec):", n_reg_alloc, "/", n_reg_dealloc)
    print("  events (sig/wait)  :", n_atom_rel, "/", n_ld_acq)
    print("  f32_accum_spills   :", n_f32_spills)

    if not has_target:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing .target sm_90a")
    if n_wgmma == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing wgmma.mma_async")
    if n_tma_load == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing TMA loads")
    if n_tma_store == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing TMA stores")
    if n_mbar == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing mbarrier.arrive.expect_tx")
    if n_reg_alloc == 0 or n_reg_dealloc == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing setmaxnreg.inc/dec")
    if expect_events and (n_atom_rel == 0 or n_ld_acq == 0):
        raise Error(String("PTX audit failed for ") + String(name) + ": missing cross-SM release/acquire events")
    # TMA descriptors must stay in `.param` space; a stack copy faults at the first TMA.
    if n_stack_ptrs > 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": kernel takes the address of stack memory (TMA descriptor not `grid_constant`?)")
    if expect_events and n_store_wait_all == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": Event signalled without waiting for the TMA store to reach global memory")
    if ".maxntid" not in asm:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing .maxntid, so setmaxnreg has no register pool to draw from")
    if n_f32_spills > 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": unexpected f32 accumulator spills to .local")


# =======================================================================
# Host-Side Launch Checks
# =======================================================================


def check_buffer(
    name: StaticString, num_elems: Int, rows: Int, cols: Int, elem_bytes: Int
) raises:
    """Rejects a buffer whose length or row pitch does not match its tensor shape."""
    if rows <= 0 or cols <= 0:
        raise Error(String(name) + ": every dimension must be positive")
    if num_elems != rows * cols:
        raise Error(
            String(name) + ": buffer holds " + String(num_elems)
            + " elements but its shape needs " + String(rows * cols)
        )
    if (cols * elem_bytes) % 16 != 0:
        raise Error(String(name) + ": TMA needs a row pitch that is a multiple of 16 bytes")


def check_length(name: StaticString, num_elems: Int, expected: Int) raises:
    if num_elems != expected:
        raise Error(
            String(name) + ": buffer holds " + String(num_elems)
            + " elements but its shape needs " + String(expected)
        )


# =======================================================================
# Host Copies of Buffers
# =======================================================================


def read_as_f32[dtype: DType](buf: DeviceBuffer[dtype]) raises -> List[Float32]:
    """Copies `buf` to a host list of `Float32`."""
    var out = List[Float32](length=len(buf), fill=0.0)
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            out[i] = host[i].cast[DType.float32]()
    return out^


def write_from_f32[dtype: DType](values: List[Float32], buf: DeviceBuffer[dtype]) raises:
    """Copies a host list into `buf`, rounding to its dtype."""
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            host[i] = values[i].cast[dtype]()


# =======================================================================
# CPU Reference & Comparison (independent of every GPU tile path)
# =======================================================================


def fill_random[dtype: DType](buf: DeviceBuffer[dtype]) raises:
    """Fills `buf` with uniform values in [-0.25, 0.25), so misplaced tiles change the result.

    The range keeps a chain of several 4096-wide f16 layers away from overflow.
    """
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            host[i] = random_float64(-0.25, 0.25).cast[dtype]()


def sample_rows(num_rows: Int, max_samples: Int) -> List[Int]:
    """Evenly spaced row indices that always include the first and last row."""
    var rows = List[Int]()
    if num_rows <= max_samples:
        for i in range(num_rows):
            rows.append(i)
        return rows^
    for i in range(max_samples):
        rows.append(i * (num_rows - 1) // (max_samples - 1))
    return rows^


def reference_matmul_row(
    a: List[Float32], b: List[Float32], k: Int, n: Int, row: Int
) -> List[Float32]:
    """Row `row` of `a @ b`, summed in f32 with a plain loop."""
    var out = List[Float32](length=n, fill=0.0)
    for kk in range(k):
        var av = a[row * k + kk]
        for j in range(n):
            out[j] += av * b[kk * n + j]
    return out^


def assert_rows_close(
    what: String, got: List[Float32], expected: List[Float32], n: Int, rows: List[Int], tol: Float32
) raises:
    """Fails on the first non-finite or out-of-tolerance element of the listed rows.

    The tolerance scales with the row's RMS: dot products cancel, so a purely
    relative bound would reject correct results near zero.
    """
    for r in rows:
        var sq = Float32(0.0)
        for j in range(n):
            sq += expected[r * n + j] * expected[r * n + j]
        var bound = tol * sqrt(sq / Float32(n)) + Float32(1e-6)
        for j in range(n):
            var g = got[r * n + j]
            var e = expected[r * n + j]
            # Written so that NaN fails: every comparison with NaN is false.
            if not (isfinite(g) and abs(g - e) <= bound):
                raise Error(
                    what + " mismatch at [" + String(r) + ", " + String(j) + "]: got "
                    + String(g) + ", expected " + String(e)
                )
