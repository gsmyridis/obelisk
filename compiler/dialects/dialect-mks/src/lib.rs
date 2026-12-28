//! MKS (`mksched`): when and where each kernel runs, attached to the kernel itself.
//!
//! `mkf` says what a kernel computes and nothing about how. This crate adds the attribute
//! [`ScheduleAttr`], which cuts a kernel's axes into tiles: tiles of a **grid** axis go to
//! different Tasks, and tiles of a **stream** axis are walked through by one Task. There are no
//! `mks` ops or types. A schedule goes onto an `mkf.kernel`, or onto an `mkg` op with a fixed
//! algorithm of its own (a *structured op*, such as `mkg.attention`), and never changes what
//! the op computes except for the order in which a reduction adds its elements.
//!
//! ```text
//! y = mkf.kernel (x, w) [
//!       in_accesses:  mkf.accesses [[d0, d2], [d2, d1]],
//!       out_accesses: mkf.accesses [[d0, d1]],
//!       schedule:     mks.schedule <grid = [d0: 128, d1: 128], stream = [d2: 64],
//!                                   wait = {in 0: stream_step}>
//!     ] : (...) -> (...) { ... }
//! ```
//!
//! Each Task of this matrix product computes one `128 x 128` tile of `y`, 64 columns of `x` at a
//! time. `x` is written by another kernel (a *gated operand*), and the Task waits for it anew
//! before each stream step.
//!
//! # Clauses of `mks.schedule`
//!
//! | Clause | Meaning |
//! | --- | --- |
//! | `grid` | Axes split between Tasks, with tile sizes |
//! | `cluster` | How many SMs share one Task, per grid axis (optional) |
//! | `stream` | Axes a Task walks through, outermost first, with tile sizes |
//! | `wait` | Whether a gated operand is awaited per `task` (the default) or per `stream_step` |
//! | `reuse` | Whether an operand that several passes read is loaded again (`reload`) or kept (`retain`) |
//!
//! # From a fused graph to `mkt`
//!
//! 1. [`schedule_graph`] (pass [`ScheduleKernels`]) attaches a schedule to every op.
//! 2. [`verify_scheduled_graph`] checks the rules S1 to S5, listed in [`verify`], and returns the
//!    [`EventPlan`]: which Events order the Tasks, with trigger counts that are constant for every
//!    value of the symbolic sizes.
//! 3. The lowering to `mkt` calls [`derive_phases`] to learn what a Task runs before, inside and
//!    after its passes over the stream axes.
//!
//! # Where things are
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`attributes`] | `mks.schedule`: definition, textual form, reading it from an op |
//! | [`analysis::footprint`] | Which part of each tensor one Task reads or writes |
//! | [`analysis::events`] | Event spans and trigger counts of each producer-consumer edge |
//! | [`analysis::phases`] | Prologue, passes, inter-pass phases and epilogue of a Task |
//! | [`verify`] | The rules S1 to S5 |
//! | [`passes`] | `ScheduleKernels` |
//!
//! The specification is `docs/Design.md`. It links to one document per analysis.

pub mod analysis;
pub use analysis::{
    DimEvents, DimTriggerCount, EdgeEvents, EventPlan, EventPlanErr, EventSpan, GatedEdge,
    PhaseBody, StreamPass, StreamPhases, derive_phases, is_schedulable_op,
};

pub mod attributes;
pub use attributes::{
    ATTR_KEY_SCHEDULE, AxisCluster, AxisPlacement, AxisTile, ReusePolicy, ScheduleAttr,
    ScheduleAttrErr, WaitGranularity, op_schedule,
};

pub mod passes;
pub use passes::{
    FewRowTiles, ManyColumnTiles, ScheduleConfig, ScheduleKernels, ScheduleKernelsErr,
    schedule_graph,
};

pub mod verify;
pub use verify::{ScheduleVerifyErr, verify_scheduled_graph};

#[cfg(test)]
mod test_util;
