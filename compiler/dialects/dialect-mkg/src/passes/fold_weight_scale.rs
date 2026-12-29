//! AR2: fold a per-column gain into the weight it is multiplied with.
//!
//! ```text
//! sum_k (x[m,k] * g[k]) * W[k,n]  ==  sum_k x[m,k] * (g[k] * W[k,n])
//! ```
//!
//! When `g` and `W` are both parameters, `g[k] * W[k,n]` can be computed once,
//! before the graph first runs (see [`split_init`](fn@super::split_init)). The
//! kernel then feeds `x` to the tensor cores exactly as it lies in shared
//! memory, with no per-element work in the inner loop.
//!
//! The weight may also be a selection of slices, `W[ids]`. The gain then goes into all of `W`:
//! `x * g` times `W[ids]` is `x` times `(g * W)[ids]`. And `x * g` may be repeated along batch
//! dimensions first.
//!
//! The rounding moves from `x * g` to `g * W`, so this is an optional pass.

use common::TypeExt;
use pliron::{
    context::{Context, Ptr},
    irbuild::IRStatus,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{
    broadcast_factors, cleanup, hoist_scale::keeps_last_dim, insert_like, is_product, product_of,
};
use crate::{
    ops::{BroadcastOp, GraphOp, MulOp, TakeOp},
    types::TensorType,
};

/// Applies AR2 to every matmul or `mkg.vecmat` whose left operand is `x * broadcast(g)`, where
/// `g` is a rank-1 parameter along `K` and the right operand is a parameter or slices of one.
///
/// `params[i]` says whether graph input `i` is a parameter.
pub fn fold_weight_scales(ctx: &mut Context, graph: GraphOp, params: &[bool]) -> Result<IRStatus> {
    let ops: Vec<_> = graph.get_entry_block(ctx).iter(ctx).collect();
    let mut changed = IRStatus::Unchanged;
    for op in ops {
        if !is_product(ctx, op) {
            continue;
        }
        // A chain `x * g1 * g2` folds one gain per step.
        let mut mark = op;
        while let Some(Site {
            repeat,
            x,
            gain,
            mul,
            weight,
            take,
        }) = find_gain(ctx, graph, params, mark)
        {
            let shape = TensorType::of_value(ctx, weight)?.shape().to_vec();
            let k = shape.len().saturating_sub(2);
            let mul_op = mul.get_operation();

            let gain = BroadcastOp::new(ctx, gain, shape, vec![k])?;
            insert_like(ctx, gain.get_operation(), mark, mul_op);
            let gain = gain.get_result_res(ctx);
            let folded = MulOp::new(ctx, weight, gain)?;
            insert_like(ctx, folded.get_operation(), mark, mul_op);

            let mut lhs = x;
            if let Some(repeat) = repeat {
                let shape = TensorType::of_value(ctx, repeat.get_result_res(ctx))?
                    .shape()
                    .to_vec();
                let dims = repeat.dims(ctx);
                let new = BroadcastOp::new(ctx, x, shape, dims)?;
                insert_like(ctx, new.get_operation(), mark, repeat.get_operation());
                lhs = new.get_result_res(ctx);
            }
            let mut rhs = folded.get_result_res(ctx);
            if let Some(take) = take {
                let new = TakeOp::new(ctx, rhs, take.get_operand_indices(ctx))?;
                insert_like(ctx, new.get_operation(), mark, take.get_operation());
                rhs = new.get_result_res(ctx);
            }

            let old_result = mark.deref(ctx).get_result(0);
            let dtype = TensorType::of_value(ctx, old_result)?.dtype();
            let new = product_of(ctx, mark, lhs, rhs, dtype)?;
            insert_like(ctx, new, mark, mark);
            let result = new.deref(ctx).get_result(0);
            old_result.replace_all_uses_with(ctx, &result);
            Operation::erase(mark, ctx);
            mark = new;
            changed = IRStatus::Changed;
        }
    }
    if changed == IRStatus::Changed {
        cleanup(ctx, graph)?;
    }
    Ok(changed)
}

/// One place where the rewrite applies: `matmul(x * broadcast(gain), weight)`.
struct Site {
    x: Value,
    gain: Value,
    /// The product `x * broadcast(gain)`.
    mul: MulOp,
    /// The broadcast between `mul` and the matmul, if there is one.
    repeat: Option<BroadcastOp>,
    /// The parameter that the matmul reads, directly or through `take`.
    weight: Value,
    take: Option<TakeOp>,
}

/// Matches `product`, a matmul or an `mkg.vecmat`.
fn find_gain(
    ctx: &Context,
    graph: GraphOp,
    params: &[bool],
    product: Ptr<Operation>,
) -> Option<Site> {
    let [mut lhs, mut weight] = [0, 1].map(|i| product.deref(ctx).get_operand(i));
    let take = weight
        .defining_op()
        .and_then(|op| Operation::get_op::<TakeOp>(op, ctx));
    if let Some(take) = take {
        weight = take.get_operand_input(ctx);
    }
    // The gain goes along `K`. A selection of vectors `[E, K]` has that dimension last, not second
    // to last.
    let selects_vectors = take.is_some() && TensorType::of_value(ctx, weight).ok()?.rank() < 3;
    if selects_vectors || !only_params(ctx, graph, params, weight) {
        return None;
    }
    let repeat = Operation::get_op::<BroadcastOp>(lhs.defining_op()?, ctx)
        .filter(|&repeat| keeps_last_dim(ctx, repeat));
    if let Some(repeat) = repeat {
        lhs = repeat.get_operand_input(ctx);
    }
    let mul = Operation::get_op::<MulOp>(lhs.defining_op()?, ctx)?;
    let k = TensorType::of_value(ctx, lhs).ok()?.rank() - 1;
    // The gain moves to the other operand, so both must have one dtype.
    let same_dtype = TensorType::of_value(ctx, lhs).ok()?.dtype()
        == TensorType::of_value(ctx, weight).ok()?.dtype();
    broadcast_factors(ctx, mul)
        .into_iter()
        .find(|(_, b)| {
            same_dtype
                && b.dims(ctx) == [k]
                && only_params(ctx, graph, params, b.get_operand_input(ctx))
        })
        .map(|(x, b)| Site {
            x,
            gain: b.get_operand_input(ctx),
            mul,
            repeat,
            weight,
            take,
        })
}

/// Whether `value` depends on parameters and constants only.
fn only_params(ctx: &Context, graph: GraphOp, params: &[bool], value: Value) -> bool {
    match value.defining_op() {
        Some(op) => op
            .deref(ctx)
            .operands()
            .all(|v| only_params(ctx, graph, params, v)),
        None => {
            value.defining_block() == Some(graph.get_entry_block(ctx))
                && params
                    .get(value.find_index(ctx))
                    .copied()
                    .unwrap_or_default()
        }
    }
}
