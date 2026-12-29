//! The passes of this crate, in the order in which they run:
//!
//! 1. [`lower_mks`]: a scheduled `mkg.graph` becomes an `mkt.graph` in Stage A.
//! 2. [`warp_specialize`]: Stage A becomes Stage B.
//! 3. [`mod@split_reductions`]: several SMs share a Task, if there are fewer Tasks than SMs.

use common::ir::clone_op;
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::cloning::IrMapping,
    operation::Operation,
    result::Result,
    value::Value,
};

use crate::{attributes::RoleConfigAttr, ops::RoleOp};

pub mod lower_mks;
pub use lower_mks::{LowerMksErr, lower_mks_to_mkt};

pub mod split_reductions;
pub use split_reductions::{SplitConfig, SplitReductionsErr, split_reductions};

pub mod warp_specialize;
pub use warp_specialize::{WarpSpecializeConfig, WarpSpecializeErr, warp_specialize_graph};

// =======================================================================
// Shared by the passes
// =======================================================================

/// A role with an empty body that receives `operands`, each of them once. It belongs to no block.
/// Also returns what stands for each operand in its body.
fn new_role(
    ctx: &mut Context,
    name: Identifier,
    config: RoleConfigAttr,
    operands: Vec<Value>,
) -> Result<(RoleOp, IrMapping)> {
    let operands = without_repeats(operands);
    let role = RoleOp::new(ctx, name, config, operands.clone())?;
    let entry = role.get_entry_block(ctx).deref(ctx);
    let mut map = IrMapping::new();
    for (outer, arg) in operands.into_iter().zip(entry.arguments()) {
        map.map_value(outer, arg);
    }
    Ok((role, map))
}

/// Copies `op` to the end of `block`. `map` says what stands for its operands there, and learns what
/// stands for its results.
fn copy(ctx: &mut Context, block: Ptr<BasicBlock>, op: Ptr<Operation>, map: &mut IrMapping) {
    clone_op(ctx, op, map).insert_at_back(block, ctx);
}

/// The operands of an op whose body uses `values`: each value once, in order of first use.
fn without_repeats(values: Vec<Value>) -> Vec<Value> {
    let mut unique = Vec::with_capacity(values.len());
    for value in values {
        if !unique.contains(&value) {
            unique.push(value);
        }
    }
    unique
}
