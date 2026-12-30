"""Checks the PTX of a kernel, on any host.

Some mistakes leave a kernel that compiles, and then faults, hangs or is slow on the GPU. The
ones that show in the instructions are caught here, without a GPU. That the instructions compute
the right thing is for the references to check.

What the assembler makes of the PTX, such as registers that it spills, does not show in it. If the
environment has `OBELISK_PTX_DIR`, each kernel is also written there as `<name>.<gpu>.ptx`, so that
`ptxas` can read it.
"""

from std.os import getenv


def _shares_unfenced_mbarriers(asm: String) -> Bool:
    """Whether a TMA load or a `barrier()` comes after an mbarrier was initialized and before both
    fences of `fence_new_mbarriers`.

    Goes through the text from top to bottom. That suffices because one thread initializes the
    mbarriers, fences them, may start loads, and falls through to the `barrier()`.
    """
    var initialized = False
    var fenced_for_cluster = False
    for line in asm.split("\n"):
        if "mbarrier.init." in line:
            initialized = True
            fenced_for_cluster = False
        elif "fence.mbarrier_init." in line:
            fenced_for_cluster = True
        elif "fence.proxy.async.shared::cta" in line and fenced_for_cluster:
            initialized = False
        elif initialized and ("bar.sync" in line or "cp.async.bulk.tensor" in line):
            return True
    return initialized


def audit_ptx(
    name: StaticString,
    asm: String,
    gpu: StaticString,
    expect_events: Bool,
    expect_gemm: Bool = True,
    expect_tma_store: Bool = True,
) raises:
    """Prints instruction counts of a kernel, and raises if one is missing or if
    something lives in local memory.

    Args:
        name: The kernel, for messages.
        asm: Its PTX.
        gpu: The architecture it must be compiled for: "sm_90a" or "sm_100a".
        expect_events: Whether it signals and waits for Events.
        expect_gemm: Whether it multiplies matrices, so that it needs tensor cores and TMA
            loads.
        expect_tma_store: Whether its GEMMs store their result with TMA. Those that are split
            along K do not.
    """
    var directory = getenv("OBELISK_PTX_DIR")
    if directory:
        with open(String(t"{directory}/{name}.{gpu}.ptx"), "w") as file:
            file.write(asm)

    var is_hopper = gpu == "sm_90a"
    var has_target = String(t".target {gpu}") in asm
    var mma = "wgmma.mma_async" if is_hopper else "tcgen05.mma"
    var mmas = asm.count(mma)
    var tma_loads = asm.count("cp.async.bulk.tensor.2d.shared")
    var tma_stores = asm.count("cp.async.bulk.tensor.2d.global")
    var expected_bytes = asm.count("mbarrier.arrive.expect_tx")
    var reg_grows = asm.count("setmaxnreg.inc")
    var reg_shrinks = asm.count("setmaxnreg.dec")
    var signals = asm.count("atom.add.release.gpu.u32")
    var waits = asm.count("ld.acquire.gpu.u32")
    var store_waits = asm.count("cp.async.bulk.wait_group \t0")
    var allocations = asm.count("tcgen05.alloc")
    var deallocations = asm.count("tcgen05.dealloc")
    var spills = asm.count("st.local.") + asm.count("ld.local.")

    print("=== PTX Audit:", name, "===")
    print("  ptx_bytes          :", asm.byte_length())
    print("  target             :", gpu if has_target else "another")
    print("  mma                :", mmas)
    print("  tma_loads          :", tma_loads)
    print("  tma_stores         :", tma_stores)
    print("  mbarrier_tx        :", expected_bytes)
    print("  setmaxnreg (inc/dec):", reg_grows, "/", reg_shrinks)
    print("  tensor memory (alloc/dealloc):", allocations, "/", deallocations)
    print("  events (sig/wait)  :", signals, "/", waits)
    print("  local_accesses     :", spills)

    var stores_tile = expect_gemm and expect_tma_store
    var problems: List[Tuple[Bool, String]] = [
        (not has_target, String(t"missing .target {gpu}")),
        (expect_gemm and mmas == 0, String(t"missing {mma}")),
        (expect_gemm and tma_loads == 0, String("missing TMA loads")),
        (stores_tile and tma_stores == 0, String("missing TMA stores")),
        (expect_gemm and expected_bytes == 0, String("missing mbarrier.arrive.expect_tx")),
        (
            is_hopper and (reg_grows == 0 or reg_shrinks == 0),
            String("missing setmaxnreg.inc/dec"),
        ),
        # A kernel that exits without freeing its tensor memory blocks the next one on that SM.
        (
            not is_hopper and expect_gemm and (allocations != 1 or deallocations != 1),
            String("tensor memory is not allocated and freed exactly once"),
        ),
        (
            expect_events and (signals == 0 or waits == 0),
            String("missing cross-SM release/acquire events"),
        ),
        # Whether such a kernel hangs depends on timing: on a B200, the same kernel hung or not
        # with a different order of loads and `barrier()`. So a run on a GPU cannot rule it out.
        (
            _shares_unfenced_mbarriers(asm),
            String("mbarriers are shared before `fence_new_mbarriers`, so TMA may miss them"),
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
            is_hopper and ".maxntid" not in asm,
            String("missing .maxntid, so setmaxnreg has no register pool to draw from"),
        ),
        (
            is_hopper and ".maxnreg" not in asm,
            String("missing .maxnreg, without which the assembler ignores setmaxnreg"),
        ),
        (spills > 0, String("values live in `.local` memory instead of registers")),
    ]
    for problem in problems:
        if problem[0]:
            raise Error(t"PTX audit failed for {name}: {problem[1]}")
