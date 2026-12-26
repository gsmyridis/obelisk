//! The check that a region uses no value from outside, shared by graphs, Tasks and roles.

use pliron::{
    common_traits::Named,
    context::{Context, Ptr},
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{immutable::walk_op, walk_advance, walk_break},
    },
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

/// An op inside `mkt.graph`, `mkt.tasks` or `mkt.role` uses a value from outside of it that it did
/// not receive as a block argument.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{op_name} body uses `{value}` defined outside of it (T1)")]
pub struct IsolationErr {
    pub op_name: String,
    pub value: String,
}

/// Checks that every operand below `root` is defined below `root`.
pub(super) fn verify_isolated(ctx: &Context, root: Ptr<Operation>) -> Result<()> {
    // `walk_op` takes a function that cannot capture anything, so `root` is part of the state.
    let mut state: (Ptr<Operation>, Option<(Ptr<Operation>, Value)>) = (root, None);
    let _ = walk_op(
        ctx,
        &mut state,
        &WALKCONFIG_PREORDER_FORWARD,
        root,
        |ctx, (root, outer_use), node| {
            let IRNode::Operation(op) = node else {
                return walk_advance();
            };
            let mut operands = op.deref(ctx).operands().collect::<Vec<_>>().into_iter();
            let outer = operands.find(|&v| !is_defined_inside(ctx, v, *root));
            match outer {
                Some(value) if op != *root => {
                    *outer_use = Some((op, value));
                    walk_break(())
                }
                _ => walk_advance(),
            }
        },
    );
    match state.1 {
        Some((op, value)) => verify_err!(
            op.deref(ctx).loc().clone(),
            IsolationErr {
                op_name: Operation::get_opid(root, ctx).to_string(),
                value: value.unique_name(ctx).to_string(),
            }
        ),
        None => Ok(()),
    }
}

fn is_defined_inside(ctx: &Context, value: Value, root: Ptr<Operation>) -> bool {
    let mut region = value.get_parent_region(ctx);
    while let Some(r) = region {
        let parent_op = r.deref(ctx).get_parent_op();
        if parent_op == root {
            return true;
        }
        region = parent_op.deref(ctx).get_parent_region(ctx);
    }
    false
}
