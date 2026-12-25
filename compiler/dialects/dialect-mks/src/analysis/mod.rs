//! Target-neutral analyses over scheduled `mkf.kernel` and `mkg.graph` IR.

pub mod events;
pub use events::{
    DimAccessPattern, DimEventSpec, DimTriggerCount, EdgeEventSpec, EventAnalysisErr, EventPlan,
    EventSpan, analyze_graph_events, is_schedulable_op,
};

pub mod phases;
pub use phases::{KernelPhases, PhaseBody, StreamPass, StreamPlan, derive_phases};
