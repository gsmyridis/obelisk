//! Passes over the kernels and structured ops of an `mkg.graph`.

pub mod schedule_kernels;
pub use schedule_kernels::{
    FewRowTiles, ManyColumnTiles, ScheduleConfig, ScheduleKernelsErr, schedule_graph,
};
