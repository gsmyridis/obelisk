//! Target-independent passes operating on `mkf` IR.

pub mod fuse;
pub mod lower;

pub use fuse::{FuseErr, FuseKernels, fuse_graph};
pub use lower::{LowerErr, LowerMkgToMkf, LowerOptions, lower_graph};

use dialect_mkg::ops::GraphOp;
use pliron::{context::Context, irbuild::IRStatus, op::Op, opts::dce::dce, result::Result};

/// Removes ops whose results never reach `mkg.output`: each would otherwise become
/// a kernel writing a buffer nobody reads, or an extra use that blocks fusion.
///
/// A graph without its terminator is still being built, so nothing in it is dead yet.
fn remove_dead_ops(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    let entry = graph.get_entry_block(ctx);
    if entry.deref(ctx).get_terminator(ctx).is_none() {
        return Ok(IRStatus::Unchanged);
    }
    dce(graph.get_operation(), ctx)
}
