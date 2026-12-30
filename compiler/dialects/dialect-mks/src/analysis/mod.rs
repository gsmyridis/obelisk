//! What a schedule implies: the order of work inside one Task, and the Events between Tasks.
//!
//! Nothing here is stored in the IR. Verification and lowering derive it again from the kernel
//! and its schedule, so it cannot get out of step with either.

pub mod events;
pub use events::{DimEvents, EdgeEvents, EventPlan, EventPlanErr, EventSpan};

pub mod footprint;
pub use footprint::{GatedEdge, is_schedulable_op, position_axes};

pub mod phases;
pub use phases::{PhaseBody, StreamPass, StreamPhases, derive_phases};

pub mod trigger_count;
pub use trigger_count::DimTriggerCount;
