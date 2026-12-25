"""Checks the PTX of a kernel, on any host."""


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
    expect_gemm: Bool = True,
    expect_tma_store: Bool = True,
) raises:
    """Validates Hopper (`sm_90a`) PTX instructions and checks that nothing lives in local memory."""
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
    var n_spills = count_substring(asm, "st.local.") + count_substring(asm, "ld.local.")

    print("=== PTX Audit:", name, "===")
    print("  ptx_bytes          :", asm.byte_length())
    print("  target_sm_90a      :", has_target)
    print("  wgmma.mma_async    :", n_wgmma)
    print("  tma_loads          :", n_tma_load)
    print("  tma_stores         :", n_tma_store)
    print("  mbarrier_tx        :", n_mbar)
    print("  setmaxnreg (inc/dec):", n_reg_alloc, "/", n_reg_dealloc)
    print("  events (sig/wait)  :", n_atom_rel, "/", n_ld_acq)
    print("  local_accesses     :", n_spills)

    if not has_target:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing .target sm_90a")
    if expect_gemm and n_wgmma == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing wgmma.mma_async")
    if expect_gemm and n_tma_load == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing TMA loads")
    if expect_gemm and expect_tma_store and n_tma_store == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing TMA stores")
    if expect_gemm and n_mbar == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing mbarrier.arrive.expect_tx")
    if n_reg_alloc == 0 or n_reg_dealloc == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing setmaxnreg.inc/dec")
    if expect_events and (n_atom_rel == 0 or n_ld_acq == 0):
        raise Error(String("PTX audit failed for ") + String(name) + ": missing cross-SM release/acquire events")
    # TMA reads descriptors from global memory; a stack copy faults at the first TMA.
    if n_stack_ptrs > 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": kernel takes the address of stack memory (a TMA descriptor was copied?)")
    if expect_gemm and expect_tma_store and expect_events and n_store_wait_all == 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": Event signalled without waiting for the TMA store to reach global memory")
    if ".maxntid" not in asm:
        raise Error(String("PTX audit failed for ") + String(name) + ": missing .maxntid, so setmaxnreg has no register pool to draw from")
    if n_spills > 0:
        raise Error(String("PTX audit failed for ") + String(name) + ": values live in `.local` memory instead of registers")
