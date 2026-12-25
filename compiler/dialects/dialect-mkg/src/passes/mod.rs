//! Algebraic rewrites and graph-level transforms on `mkg.graph`.
//!
//! The rewrites here change rounding, so each one is its own pass that a
//! caller turns on or off. Nothing below `mkg` may do what they do.

pub mod fold_weight_scale;
pub use fold_weight_scale::fold_weight_scales;

pub mod hoist_scale;
pub use hoist_scale::{HoistScaleOptions, hoist_scales};

pub mod split_init;
pub use split_init::{InitSplit, InputSource, split_init};

use pliron::{
    context::{Context, Ptr},
    irbuild::IRStatus,
    op::Op,
    operation::Operation,
    opts::dce::dce,
    parsable::parse_from_str,
    result::{ExpectOk, Result},
    value::Value,
};

use crate::ops::{BroadcastOp, GraphOp, MulOp};

#[cfg(test)]
mod tests;

/// Which algebraic rewrites run, and with what guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewriteOptions {
    /// AR1: `matmul(x * s, W) -> matmul(x, W) * s`.
    pub hoist_scales: bool,
    /// AR2: `matmul(x * g, W) -> matmul(x, g * W)` for parameters `g` and `W`.
    pub fold_weight_scales: bool,
    /// Lets AR1 apply to `f16` matmuls. Off by default: an unnormalised `f16`
    /// activation can overflow.
    pub allow_f16_scale_hoist: bool,
}

impl Default for RewriteOptions {
    fn default() -> Self {
        Self {
            hoist_scales: true,
            fold_weight_scales: true,
            allow_f16_scale_hoist: false,
        }
    }
}

/// Runs the enabled rewrites, AR1 before AR2: hoisting `inv_rms` is what puts
/// `x * gamma` directly in front of the matmul.
///
/// `params[i]` says whether graph input `i` is a parameter: a tensor that is
/// fixed before the graph first runs.
pub fn rewrite_graph(
    ctx: &mut Context,
    graph: GraphOp,
    params: &[bool],
    opts: &RewriteOptions,
) -> Result<IRStatus> {
    let mut changed = IRStatus::Unchanged;
    if opts.hoist_scales {
        let hoist = HoistScaleOptions {
            allow_f16: opts.allow_f16_scale_hoist,
        };
        changed |= hoist_scales(ctx, graph, hoist)?;
    }
    if opts.fold_weight_scales {
        changed |= fold_weight_scales(ctx, graph, params)?;
    }
    Ok(changed)
}

/// The pre-norm SwiGLU block of Qwen3-1.7B as the front end traces it, after
/// [`rewrite_graph`] and [`split_init`]: a shared starting point for the tests
/// of every later stage.
///
/// # Panics
///
/// Panics if a pass fails.
pub fn swiglu_fixture(ctx: &mut Context) -> (GraphOp, InitSplit) {
    let text = include_str!("../../testdata/swiglu.mkg");
    let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
    let graph = Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph");
    let params = [false, true, true, true, true];
    rewrite_graph(ctx, graph, &params, &RewriteOptions::default()).expect_ok(ctx);
    let split = split_init(ctx, graph, &params)
        .expect_ok(ctx)
        .expect("the gain folds into the weights");
    (graph, split)
}

/// Inserts `op` before `mark` and gives it `mark_loc_of`'s source location, so
/// that a rewritten op still points at the source op it stands for.
fn insert_like(ctx: &Context, op: Ptr<Operation>, mark: Ptr<Operation>, like: Ptr<Operation>) {
    let loc = like.deref(ctx).loc().clone();
    op.deref_mut(ctx).set_loc(loc);
    op.insert_before(ctx, mark);
}

/// The two ways to read `mul` as `scaled * broadcast`, for each operand that
/// is a broadcast.
fn broadcast_factors(ctx: &Context, mul: MulOp) -> Vec<(Value, BroadcastOp)> {
    let (l, r) = (mul.get_operand_lhs(ctx), mul.get_operand_rhs(ctx));
    [(l, r), (r, l)]
        .into_iter()
        .filter_map(|(other, b)| {
            let b = Operation::get_op::<BroadcastOp>(b.defining_op()?, ctx)?;
            Some((other, b))
        })
        .collect()
}

/// Removes ops that no longer reach the output.
fn cleanup(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    dce(graph.get_operation(), ctx)
}
