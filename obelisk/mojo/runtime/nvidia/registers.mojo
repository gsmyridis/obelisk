"""Keeps the threads of a megakernel within their registers.

A thread has a fixed number of registers, and what does not fit is spilled to memory. Two things
matter: how many registers a thread is launched with, and how long each value stays in one.
"""

from std.sys._assembly import inlined_assembly

# =======================================================================
# Registers at launch
# =======================================================================

comptime MAX_REGISTERS_METADATA = "nvvm.maxnreg".value
"""Names the registers per thread at launch in `@__llvm_metadata`, as `.maxnreg` in PTX.

`setmaxnreg` moves registers between warpgroups, and needs to know how many they start with. Without
this declaration the assembler ignores every `setmaxnreg`, with no more than a remark, and gives all
threads the number that it picks itself. `max.gpu` has a name for `.maxntid` but none for this.
The value must be a builtin integer, such as `__mlir_attr.`200 : i32``.
"""


# =======================================================================
# Position in the grid, read where it is needed
#
# All layers of a model run in one loop. Whatever a Task family computes from the position of its
# thread is the same in every round, so the compiler moves it in front of the loop, and then it
# occupies a register during all other families. For a model of five kernels per layer that was a
# quarter of the budget, and kernels that need no spill on their own spilled in the megakernel.
#
# Computing the values again costs a few cycles per family. These functions make the compiler do
# that: it must not move or merge an assembly statement with a side effect, nor what depends on it.
# =======================================================================


@inline(.always)
def read_sm_id() -> Int:
    """Reads which SM of the grid this is."""
    return Int(
        inlined_assembly["mov.u32 $0, %ctaid.x;", UInt32, constraints="=r", has_side_effect=True]()
    )


@inline(.always)
def read_num_sms() -> Int:
    """Reads how many SMs the grid has."""
    return Int(
        inlined_assembly["mov.u32 $0, %nctaid.x;", UInt32, constraints="=r", has_side_effect=True]()
    )


@inline(.always)
def read_thread_id() -> Int:
    """Reads which thread of its SM this is."""
    return Int(
        inlined_assembly["mov.u32 $0, %tid.x;", UInt32, constraints="=r", has_side_effect=True]()
    )
