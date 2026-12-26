//! The passes of `mkf`, in the order they run. Neither knows anything about a GPU.
//!
//! 1. [`LowerMkgToMkf`] turns each `mkg` op into a kernel of its own.
//! 2. [`FuseKernels`] combines kernels, so that fewer tensors travel through HBM.
//!
//! Each is also a plain function on a graph: [`lower_graph`] and [`fuse_graph`].

pub mod lower;
pub use lower::{LowerErr, LowerMkgToMkf, LowerOptions, lower_graph};

pub mod fuse;
pub use fuse::{FuseKernels, fuse_graph};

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

/// The position of `item` in `list`, after appending it if it is not there.
///
/// Kernels have a handful of operands, so a linear search is enough.
fn index_or_push<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    list.iter().position(|x| *x == item).unwrap_or_else(|| {
        list.push(item);
        list.len() - 1
    })
}
