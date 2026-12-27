"""Declares how many registers a kernel's threads have at launch."""

comptime MAX_REGISTERS_METADATA = "nvvm.maxnreg".value
"""Names the registers per thread at launch in `@__llvm_metadata`, as `.maxnreg` in PTX.

`setmaxnreg` moves registers between warpgroups, and needs to know how many they start with. Without
this declaration the assembler ignores every `setmaxnreg`, with no more than a remark, and gives all
threads the number that it picks itself. `max.gpu` has a name for `.maxntid` but none for this.
The value must be a builtin integer, such as `__mlir_attr.`200 : i32``.
"""
