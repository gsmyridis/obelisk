//! Transforms from `mkg.graph` to `mkg.graph`, one file for each.
//!
//! [`fuse_attention`](fn@fuse_attention) runs first, and [`expand_rms_norms`] writes out the norms
//! that it leaves. Neither changes a result. [`rewrite_graph`] then runs the algebraic rewrites, AR1
//! ([`hoist_scales`]) and AR2 ([`fold_weight_scales`]). They change rounding, so a caller can turn
//! each one off, and nothing below `mkg` may do what they do. [`split_init`](fn@split_init) runs
//! after them and changes no result.
//!
//! `docs/AlgebraicRewrites.md` derives the rules.

pub mod fuse_attention;
pub use fuse_attention::fuse_attention;

pub mod expand_rms_norm;
pub use expand_rms_norm::expand_rms_norms;

pub mod fold_weight_scale;
pub use fold_weight_scale::fold_weight_scales;

pub mod hoist_scale;
pub use hoist_scale::{HoistScaleOptions, hoist_scales};

pub mod split_init;
pub use split_init::{InitSplit, InputSource, split_init};

use common::DType;
use pliron::{
    context::{Context, Ptr},
    irbuild::IRStatus,
    op::{Op, op_cast, op_impls},
    operation::Operation,
    opts::dce::dce,
    result::Result,
    value::Value,
};

use crate::{
    interfaces::ProductOpInterface,
    ops::{BroadcastOp, GraphOp, MulOp},
};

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

/// Whether `op` is a matmul or another product of its two operands.
fn is_product(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_impls::<dyn ProductOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// Creates the product `op` of other operands. See [`ProductOpInterface::with_operands`].
fn product_of(
    ctx: &mut Context,
    op: Ptr<Operation>,
    lhs: Value,
    rhs: Value,
    dtype: DType,
) -> Result<Ptr<Operation>> {
    let op = Operation::get_op_dyn(op, ctx);
    let product = op_cast::<dyn ProductOpInterface>(&*op).expect("the caller checked `is_product`");
    product.with_operands(ctx, lhs, rhs, dtype)
}

/// Inserts `op` before `mark` and gives it the source location of `like`, so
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
