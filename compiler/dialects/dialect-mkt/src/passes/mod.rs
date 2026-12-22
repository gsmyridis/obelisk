//! Lowering and specialization passes in `dialect-mkt`:
//!
//! - [`lower_mks`] (`lower_mks_to_mkt`): Stage A lowering from a scheduled
//!   `mkg.graph` (of `mkf.kernel` ops with `#mks.schedule`) to an unspecialized
//!   `mkt.graph` (Stage-1 logical HBM buffers, exact cross-SM Event families,
//!   and sequential tiled `mkt.task_family` bodies).
//! - [`warp_spec`] (`WarpSpecialize` / `warp_specialize_graph`): Stage B
//!   intra-SM warp specialization rewriting Stage-A `mkt.task_family` bodies
//!   into bounded FIFO `mkt.channel`s and isolated `@loader` / `@consumer` /
//!   `@storer` `mkt.role`s using linear SMEM pages and explicit async tokens.

pub mod lower_mks;
pub mod warp_spec;

pub use lower_mks::{LowerMksErr, lower_mks_to_mkt};
pub use warp_spec::{
    RoleBudget, WarpSpecConfig, WarpSpecErr, WarpSpecialize, warp_specialize_graph,
};
