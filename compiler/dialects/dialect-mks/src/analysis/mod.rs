//! Target-neutral analyses over scheduled `mkf.kernel` and `mkg.graph` IR.

pub mod events;
pub use events::{
    DimAccess, DimEventSpec, DimTriggerFactor, EdgeEventSpec, EventAnalysisErr, EventPlan,
    EventSpan, analyze_graph_events,
};

pub mod phases;
pub use phases::{KernelPhases, PhaseBody, StreamPass, StreamPlan, derive_phases};
