//! Passes over the kernels and structured ops of an `mkg.graph`.

pub mod schedule_kernels;
pub use schedule_kernels::{ScheduleConfig, ScheduleKernels, ScheduleKernelsErr, schedule_graph};
