"""Obelisk Hopper (`sm_90a`) Megakernel Runtime Primitives.

Target-locked Mojo building blocks consumed by `mkgen`-emitted megakernels:
  - Cross-SM Event synchronization (`atom.add.release.gpu` / `ld.acquire.gpu`)
  - Grouped-M L2-aware 2D grid rasterization (`swizzle_grid_2d`)
  - Exact Hopper `m64nNk16` WGMMA register-fragment epilogue (`write_wgmma_accum_to_smem`)
  - Static PTX audit helper (`audit_ptx`) for emit-only `sm_90a` verification
"""

from std.math import max as math_max
from std.sys._assembly import inlined_assembly
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout


# =======================================================================
# Cross-SM Event Synchronization (MPK tGraph / Obelisk mkt.event_*)
# =======================================================================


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
    """Acquire-spins until `ev_ptr[idx] >= trigger` (GPU-scope visibility)."""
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
    if n_f32_spills > 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": unexpected f32 accumulator spills to .local")
