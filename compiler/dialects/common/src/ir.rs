//! Shared Pliron IR traversal helpers used across Obelisk dialects.

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

/// Finds the producing operations of a value in a basic block.
///
/// If `val` is an `OpResult` of an operation directly inside `block`,
/// returns `(defining_op, result_index)`. Block arguments and results
/// defined outside `block` return `None`.
pub fn find_producer_in_block(
    ctx: &Context,
    val: Value,
    block: Ptr<BasicBlock>,
) -> Option<(Ptr<Operation>, usize)> {
    let prod_op = val.defining_op()?;
    let prod_ref = prod_op.deref(ctx);
    if prod_ref.get_parent_block() != Some(block) {
        return None;
    }
    let res_idx = (0..prod_ref.get_num_results()).find(|&r| prod_ref.get_result(r) == val)?;
    Some((prod_op, res_idx))
}
