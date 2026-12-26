# Design

## The design space: four decisions

Every megakernel compiler has to make the same four decisions, and each one can be made by a person, by the compiler, or by the runtime.
Existing compilers like MPK, and HazyResearch make different choices at each step, and the choices on scheduling shapes most of the others.

1. **Decomposition: how each operator splits into tasks.**
   A `4096x12_288` matrix multiply might become 96 tasks of 128 output columns each, or 48 tasks with a split K dimension.
   More tasks means more parallelism and finer dependencies, but also more synchronisation and less work per task to hide latency.
2. **Dependency tracking: how does a task know its inputs are ready.**
   The compiler must work out which producer tasks write the data each consumer task reads, then turn that into counters in global memory.
   Too coarse, and consumers wait for producers they don't need. Too fine, and the kernel spends its time updating and polling counters.
3. **Scheduling: who decides which SM runs which task, and when is that decided.**
   The choice ranges from fully at run-time (a scheduler on the GPU reacts to finished tasks) to fully at compile time (a fixed list per SM).
   In between sit simple rules such as round-robin, and hardware help such as Cluster Launch Control.
4. **Execution: how does one SM run a sequence of tasks.**
   A generic loop can hand the whole block to each task in turn.
   Alternatively, a runtime can fix the warp roles and the shared-memory layout so the next task's loads overlap the current task's compute.

A fifth, practical choice sits in front of these: the **front-end**, meaning how the model gets into the compiler at all.
One can trace PyTorch, or can design a new API.
