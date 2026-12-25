//! MKS (`mksched`) dialect: target-neutral schedules attached onto `mkf.kernel`
//! operations without duplicating `mkf` ops or types.

pub mod analysis;
pub use analysis::{
    DimAccessPattern, DimEventSpec, DimTriggerCount, EdgeEventSpec, EventAnalysisErr, EventPlan,
    EventSpan, KernelPhases, PhaseBody, StreamPass, StreamPlan, analyze_graph_events,
    derive_phases, is_schedulable_op,
};

pub mod attributes;
pub use attributes::{
    ATTR_KEY_SCHEDULE, AxisCluster, AxisPlacement, AxisTile, KernelScheduleExt, ReusePolicy,
    ScheduleAttr, ScheduleAttrVerifyErr, WaitGranularity,
};

pub mod passes;
pub use passes::{ScheduleConfig, ScheduleErr, ScheduleKernels, schedule_graph};

pub mod verify;
pub use verify::{ScheduleVerifyErr, verify_kernel_schedule, verify_scheduled_graph};
