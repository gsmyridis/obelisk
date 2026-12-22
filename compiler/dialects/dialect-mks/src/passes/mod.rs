//! Scheduling passes over lowered `mkf.kernel` graphs in `mkg.graph`.

pub mod schedule;

pub use schedule::{ScheduleConfig, ScheduleErr, ScheduleKernels, schedule_graph};
