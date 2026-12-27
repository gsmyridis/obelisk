"""Checks the PTX of a kernel, on any host.

Some mistakes leave a kernel that compiles, and then faults, hangs or is slow on the GPU. The
ones that show in the instructions are caught here, without a GPU. That the instructions compute
the right thing is for the references to check.
"""


def audit_ptx(
    name: StaticString,
    asm: String,
    expect_events: Bool,
    expect_gemm: Bool = True,
    expect_tma_store: Bool = True,
) raises:
    """Prints instruction counts of a Hopper kernel, and raises if one is missing or if
    something lives in local memory.

    Args:
        name: The kernel, for messages.
        asm: Its PTX.
        expect_events: Whether it signals and waits for Events.
        expect_gemm: Whether it multiplies matrices, so that it needs WGMMA and TMA loads.
        expect_tma_store: Whether its GEMMs store their result with TMA. Those that are split
            along K do not.
    """
    var has_target = ".target sm_90a" in asm
    var wgmmas = asm.count("wgmma.mma_async")
    var tma_loads = asm.count("cp.async.bulk.tensor.2d.shared")
    var tma_stores = asm.count("cp.async.bulk.tensor.2d.global")
    var expected_bytes = asm.count("mbarrier.arrive.expect_tx")
    var reg_grows = asm.count("setmaxnreg.inc")
    var reg_shrinks = asm.count("setmaxnreg.dec")
    var signals = asm.count("atom.add.release.gpu.u32")
    var waits = asm.count("ld.acquire.gpu.u32")
    var store_waits = asm.count("cp.async.bulk.wait_group \t0")
    var spills = asm.count("st.local.") + asm.count("ld.local.")

    print("=== PTX Audit:", name, "===")
    print("  ptx_bytes          :", asm.byte_length())
    print("  target_sm_90a      :", has_target)
    print("  wgmma.mma_async    :", wgmmas)
    print("  tma_loads          :", tma_loads)
    print("  tma_stores         :", tma_stores)
    print("  mbarrier_tx        :", expected_bytes)
    print("  setmaxnreg (inc/dec):", reg_grows, "/", reg_shrinks)
    print("  events (sig/wait)  :", signals, "/", waits)
    print("  local_accesses     :", spills)

    var stores_tile = expect_gemm and expect_tma_store
    var problems: List[Tuple[Bool, String]] = [
        (not has_target, String("missing .target sm_90a")),
        (expect_gemm and wgmmas == 0, String("missing wgmma.mma_async")),
        (expect_gemm and tma_loads == 0, String("missing TMA loads")),
        (stores_tile and tma_stores == 0, String("missing TMA stores")),
        (expect_gemm and expected_bytes == 0, String("missing mbarrier.arrive.expect_tx")),
        (reg_grows == 0 or reg_shrinks == 0, String("missing setmaxnreg.inc/dec")),
        (
            expect_events and (signals == 0 or waits == 0),
            String("missing cross-SM release/acquire events"),
        ),
        # TMA reads descriptors from global memory; a stack copy faults at the first TMA.
        (
            "cvta.local" in asm,
            String("kernel takes the address of stack memory (a TMA descriptor was copied?)"),
        ),
        (
            stores_tile and expect_events and store_waits == 0,
            String("Event signalled without waiting for the TMA store to reach global memory"),
        ),
        (
            ".maxntid" not in asm,
            String("missing .maxntid, so setmaxnreg has no register pool to draw from"),
        ),
        (
            ".maxnreg" not in asm,
            String("missing .maxnreg, without which the assembler ignores setmaxnreg"),
        ),
        (spills > 0, String("values live in `.local` memory instead of registers")),
    ]
    for problem in problems:
        if problem[0]:
            raise Error(t"PTX audit failed for {name}: {problem[1]}")
