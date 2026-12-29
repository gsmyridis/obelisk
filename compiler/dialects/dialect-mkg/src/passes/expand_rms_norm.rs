//! Writes every `mkg.rms_norm` out in smaller ops.
//!
//! ```text
//! wide = cast (x) to f32
//! inv  = rsqrt (reduce <add> (wide * wide) * (1 / D) + eps)
//! y    = cast (cast (wide * inv) to T) to R * cast (gain) to R
//! ```
//!
//! `T` is the dtype of `x` and `R` that of the result. A cast between equal dtypes is left out.
//!
//! The later passes and dialects know sums, products and functions of an element, and not what a
//! norm is. This is how the scale of a norm can move past a matmul: that rewrite asks only whether
//! a factor is constant along a row.

use common::{Combiner, DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::OneResultInterface,
    context::{Context, Ptr},
    irbuild::IRStatus,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::insert_like;
use crate::{
    ops::{AddOp, BroadcastOp, CastOp, ConstOp, GraphOp, MulOp, ReduceOp, RmsNormOp, RsqrtOp},
    types::TensorType,
};

/// Replaces every `mkg.rms_norm` of `graph` by the ops in the [module docs](self). They round where
/// the op does, so no result changes.
pub fn expand_rms_norms(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    let ops: Vec<_> = graph.get_entry_block(ctx).iter(ctx).collect();
    let mut changed = IRStatus::Unchanged;
    for op in ops {
        if let Some(norm) = Operation::get_op::<RmsNormOp>(op, ctx) {
            let expanded = expand(ctx, norm)?;
            norm.get_result_res(ctx)
                .replace_all_uses_with(ctx, &expanded);
            Operation::erase(op, ctx);
            changed = IRStatus::Changed;
        }
    }
    Ok(changed)
}

/// Writes `norm` out in front of it and returns the value that replaces its result.
fn expand(ctx: &mut Context, norm: RmsNormOp) -> Result<Value> {
    let x = norm.get_operand_input(ctx);
    let gain = norm.get_operand_gain(ctx);
    let eps = norm.eps(ctx);
    let result_dtype = TensorType::of_value(ctx, norm.get_result_res(ctx))?.dtype();
    let (shape, dtype) = {
        let ty = TensorType::of_value(ctx, x)?;
        (ty.shape().to_vec(), ty.dtype())
    };
    let Some((&Dim::Static(size), rows)) = shape.split_last() else {
        unreachable!("the verifier requires a static last dimension");
    };
    let last = rows.len();
    let at = norm.get_operation();

    let wide = cast(ctx, at, x, DType::F32)?;
    let square = MulOp::new(ctx, wide, wide)?;
    let square = insert(ctx, at, square);
    let sum = ReduceOp::new(ctx, Combiner::Add, square, vec![last])?;
    let sum = insert(ctx, at, sum);
    let weight = constant_like(ctx, at, 1.0 / size as f64, sum)?;
    let mean = MulOp::new(ctx, sum, weight)?;
    let mean = insert(ctx, at, mean);
    let eps = constant_like(ctx, at, eps, mean)?;
    let variance = AddOp::new(ctx, mean, eps)?;
    let variance = insert(ctx, at, variance);
    let inv_rms = RsqrtOp::new(ctx, variance)?;
    let inv_rms = insert(ctx, at, inv_rms);
    let per_row = BroadcastOp::new(ctx, inv_rms, shape.clone(), (0..last).collect())?;
    let per_row = insert(ctx, at, per_row);
    let scaled = MulOp::new(ctx, wide, per_row)?;
    let scaled = insert(ctx, at, scaled);

    let rounded = cast(ctx, at, scaled, dtype)?;
    let rounded = cast(ctx, at, rounded, result_dtype)?;
    let gain = cast(ctx, at, gain, result_dtype)?;
    let gain = repeat(ctx, at, gain, shape, vec![last])?;
    let result = MulOp::new(ctx, rounded, gain)?;
    Ok(insert(ctx, at, result))
}

// =======================================================================
// Helpers
// =======================================================================

/// Inserts `op` before the norm `at`, with its location, and returns the result.
fn insert(ctx: &Context, at: Ptr<Operation>, op: impl OneResultInterface) -> Value {
    insert_like(ctx, op.get_operation(), at, at);
    op.get_result(ctx)
}

fn cast(ctx: &mut Context, at: Ptr<Operation>, value: Value, dtype: DType) -> Result<Value> {
    if TensorType::of_value(ctx, value)?.dtype() == dtype {
        return Ok(value);
    }
    let op = CastOp::new(ctx, value, dtype)?;
    Ok(insert(ctx, at, op))
}

/// Broadcasts `value` unless it has the rank of `shape` already.
fn repeat(
    ctx: &mut Context,
    at: Ptr<Operation>,
    value: Value,
    shape: Vec<Dim>,
    dims: Vec<usize>,
) -> Result<Value> {
    if TensorType::of_value(ctx, value)?.rank() == shape.len() {
        return Ok(value);
    }
    let op = BroadcastOp::new(ctx, value, shape, dims)?;
    Ok(insert(ctx, at, op))
}

/// `number` with the type of `like`.
fn constant_like(ctx: &mut Context, at: Ptr<Operation>, number: f64, like: Value) -> Result<Value> {
    let (shape, dtype, device) = {
        let ty = TensorType::of_value(ctx, like)?;
        (ty.shape().to_vec(), ty.dtype(), ty.device())
    };
    let op = ConstOp::new(ctx, number, dtype, device);
    let scalar = insert(ctx, at, op);
    repeat(ctx, at, scalar, shape, vec![])
}
