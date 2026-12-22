"""Obelisk Hopper (`sm_90a`) Megakernel Runtime Primitives.

Target-locked Mojo building blocks consumed by `mkgen`-emitted megakernels:
  - Cross-SM Event synchronization (`atom.add.release.gpu` / `ld.acquire.gpu`)
  - Grouped-M L2-aware 2D grid rasterization (`swizzle_grid_2d`)
  - Exact Hopper `m64nNk16` WGMMA register-fragment epilogue (`write_wgmma_accum_to_smem`)
  - Static PTX audit helper (`audit_ptx`) for emit-only `sm_90a` verification
  - Host-side launch checks and a CPU reference matmul for the emitted harness
"""

from std.math import isfinite, max as math_max, sqrt
from std.random import random_float64
from std.sys._assembly import inlined_assembly
from max.gpu.host import DeviceBuffer
from max.gpu.memory import AddressSpace
from max.gpu.sync import cp_async_bulk_wait_group
from layout import TileTensor, TensorLayout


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
# Hopper WGMMA (m64nNk16 f32) Register-Fragment -> SMEM Epilogue
# =======================================================================


@always_inline
def write_wgmma_accum_to_smem[
    BM: Int,
    BN: Int,
    NUM_CONSUMER_WGS: Int,
    out_dtype: DType,
    apply_relu: Bool,
    RegLayout: TensorLayout,
    OutLayout: TensorLayout,
    RegOrigin: MutOrigin,
    OutOrigin: MutOrigin,
](
    c_reg: TileTensor[DType.float32, RegLayout, RegOrigin, address_space=AddressSpace.local],
    smem_c: TileTensor[out_dtype, OutLayout, OutOrigin, address_space=AddressSpace.shared],
    wg_idx: Int,
    tid_in_wg: Int,
):
    """Casts `m64n{BN}k16` f32 WGMMA accumulator registers (with optional ReLU)
    into row-major `[BM, BN]` SMEM using the PTX ISA fragment mapping.
    """
    comptime assert c_reg.flat_rank == 2, "expected 2D c_reg fragment"
    comptime assert smem_c.flat_rank == 2, "expected 2D SMEM output page"
    comptime NUM_N_CHUNKS = BN // 8
    comptime NUM_M_ITERS = BM // (NUM_CONSUMER_WGS * 64)

    var warp_in_wg = tid_in_wg >> 5
    var lane = tid_in_wg & 31
    var group_id = lane >> 2
    var tid_in_group = lane & 3

    comptime for m_iter in range(NUM_M_ITERS):
        var row_base = (m_iter * NUM_CONSUMER_WGS + wg_idx) * 64 + warp_in_wg * 16
        var r0 = row_base + group_id
        var r1 = r0 + 8

        comptime for n_chunk in range(NUM_N_CHUNKS):
            var c0 = n_chunk * 8 + tid_in_group * 2
            var c1 = c0 + 1
            comptime base = n_chunk * 4

            var v0 = rebind[Scalar[DType.float32]](c_reg[m_iter, base + 0])
            var v1 = rebind[Scalar[DType.float32]](c_reg[m_iter, base + 1])
            var v2 = rebind[Scalar[DType.float32]](c_reg[m_iter, base + 2])
            var v3 = rebind[Scalar[DType.float32]](c_reg[m_iter, base + 3])

            comptime if apply_relu:
                v0 = math_max(v0, Float32(0.0))
                v1 = math_max(v1, Float32(0.0))
                v2 = math_max(v2, Float32(0.0))
                v3 = math_max(v3, Float32(0.0))

            smem_c[r0, c0] = rebind[smem_c.ElementType](v0.cast[out_dtype]())
            smem_c[r0, c1] = rebind[smem_c.ElementType](v1.cast[out_dtype]())
            smem_c[r1, c0] = rebind[smem_c.ElementType](v2.cast[out_dtype]())
            smem_c[r1, c1] = rebind[smem_c.ElementType](v3.cast[out_dtype]())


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


def read_as_f32[dtype: DType](buf: DeviceBuffer[dtype]) raises -> List[Float32]:
    """Copies `buf` to a host list of `Float32`."""
    var out = List[Float32](length=len(buf), fill=0.0)
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            out[i] = host[i].cast[DType.float32]()
    return out^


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


def reference_matmul_rows[
    out_dtype: DType, apply_relu: Bool
](
    a: List[Float32], b: List[Float32], k: Int, n: Int, rows: List[Int], num_rows: Int
) -> List[Float32]:
    """Computes the listed rows of `relu?(a @ b)` with a plain triple loop.

    Accumulates in f32 and rounds through `out_dtype`, as the kernel does. Rows
    that are not listed stay zero.
    """
    var out = List[Float32](length=num_rows * n, fill=0.0)
    for r in rows:
        for kk in range(k):
            var av = a[r * k + kk]
            var b_base = kk * n
            var o_base = r * n
            for j in range(n):
                out[o_base + j] += av * b[b_base + j]
        for j in range(n):
            var v = out[r * n + j]
            comptime if apply_relu:
                v = math_max(v, Float32(0.0))
            out[r * n + j] = v.cast[out_dtype]().cast[DType.float32]()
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
