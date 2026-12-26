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
//! The rounding moves from `x * g` to `g * W`, so this is an optional pass.

use common::TypeExt;
use pliron::{
    context::Context, irbuild::IRStatus, op::Op, operation::Operation, result::Result, value::Value,
};

use super::{broadcast_factors, cleanup, insert_like};
use crate::{
    ops::{BroadcastOp, GraphOp, MatmulOp, MulOp},
    types::TensorType,
};

/// Applies AR2 to every matmul whose left operand is `x * broadcast(g)`, where
/// `g` is a rank-1 parameter along `K` and the right operand is a parameter.
///
/// `params[i]` says whether graph input `i` is a parameter.
pub fn fold_weight_scales(ctx: &mut Context, graph: GraphOp, params: &[bool]) -> Result<IRStatus> {
    let ops: Vec<_> = graph.get_entry_block(ctx).iter(ctx).collect();
    let mut changed = IRStatus::Unchanged;
    for op in ops {
        let Some(matmul) = Operation::get_op::<MatmulOp>(op, ctx) else {
            continue;
        };
        // A chain `x * g1 * g2` folds one gain per step.
        let mut current = matmul;
        while let Some((x, gain, mul)) = find_gain(ctx, graph, params, current) {
            let weight = current.get_operand_rhs(ctx);
            let shape = TensorType::of_value(ctx, weight)?.shape().to_vec();
            let k = shape.len().saturating_sub(2);
            let mark = current.get_operation();
            let mul_op = mul.get_operation();

            let gain = BroadcastOp::new(ctx, gain, shape, vec![k])?;
            insert_like(ctx, gain.get_operation(), mark, mul_op);
            let gain = gain.get_result_res(ctx);
            let folded = MulOp::new(ctx, weight, gain)?;
            insert_like(ctx, folded.get_operation(), mark, mul_op);

            let dtype = TensorType::of_value(ctx, current.get_result_res(ctx))?.dtype();
            let new = MatmulOp::new(ctx, x, folded.get_result_res(ctx), dtype)?;
            insert_like(ctx, new.get_operation(), mark, mark);
            let result = new.get_result_res(ctx);
            current
                .get_result_res(ctx)
                .replace_all_uses_with(ctx, &result);
            Operation::erase(mark, ctx);
            current = new;
            changed = IRStatus::Changed;
        }
    }
    if changed == IRStatus::Changed {
        cleanup(ctx, graph)?;
    }
    Ok(changed)
}

/// Matches `matmul(x * broadcast(g), W)`, returning `(x, g, mul)`.
fn find_gain(
    ctx: &Context,
    graph: GraphOp,
    params: &[bool],
    matmul: MatmulOp,
) -> Option<(Value, Value, MulOp)> {
    if !only_params(ctx, graph, params, matmul.get_operand_rhs(ctx)) {
        return None;
    }
    let lhs = matmul.get_operand_lhs(ctx);
    let mul = Operation::get_op::<MulOp>(lhs.defining_op()?, ctx)?;
    let k = TensorType::of_value(ctx, lhs).ok()?.rank() - 1;
    // The gain moves to the other operand, so both must have one dtype.
    let same_dtype = TensorType::of_value(ctx, lhs).ok()?.dtype()
        == TensorType::of_value(ctx, matmul.get_operand_rhs(ctx))
            .ok()?
            .dtype();
    broadcast_factors(ctx, mul)
        .into_iter()
        .find(|(_, b)| {
            same_dtype
                && b.dims(ctx) == [k]
                && only_params(ctx, graph, params, b.get_operand_input(ctx))
        })
        .map(|(x, b)| (x, b.get_operand_input(ctx), mul))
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
