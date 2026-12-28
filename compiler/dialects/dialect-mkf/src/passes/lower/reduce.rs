//! Lowering of `mkg.reduce`.

use common::TypeExt;
use dialect_mkg::{ops::ReduceOp as MkgReduceOp, types::TensorType};
use pliron::{context::Context, op::Op, result::Result, r#type::Typed};

use super::{first_axes, views::resolve_transposes};
use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::AxisSet,
    ops::{KernelOp, ReduceOp},
};

/// Lowers `mkg.reduce` to a kernel that holds one `mkf.reduce`.
///
/// The kept dimensions get the first axes and the reduced ones the last, the order that a matmul
/// uses too: `reduce (x) dims [0]` of a rank-2 tensor reads `x[d1, d0]` and writes `y[d0]`.
pub(super) fn lower_reduce(ctx: &mut Context, reduce: MkgReduceOp) -> Result<KernelOp> {
    let input = reduce.get_operand_input(ctx);
    let res_ty = reduce.get_result_res(ctx).get_type(ctx);
    let rank = TensorType::of_value(ctx, input)?.rank();
    let reduced_dims = reduce.dims(ctx);

    let kept_dims: Vec<usize> = (0..rank).filter(|d| !reduced_dims.contains(d)).collect();
    let axes = first_axes(rank)?;
    let mut read = vec![AccessEntry::PinnedZero; rank];
    for (&dim, &axis) in kept_dims.iter().chain(&reduced_dims).zip(&axes) {
        read[dim] = AccessEntry::Axis(axis);
    }
    let written: Vec<_> = kept_dims.iter().map(|&dim| read[dim]).collect();
    let reduced = AxisSet::from_axes(&axes[kept_dims.len()..]);

    let (input, read) = resolve_transposes(ctx, input, read);

    let kernel = KernelOp::new(
        ctx,
        vec![input],
        vec![res_ty],
        AccessesAttr::new(vec![AccessMap::new(read)?]),
        AccessesAttr::new(vec![AccessMap::new(written)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let arg = body.deref(ctx).get_argument(0);
    let combined = ReduceOp::new(ctx, reduce.combiner(ctx), arg, reduced)?;
    combined.get_operation().insert_at_back(body, ctx);
    kernel.set_yield(ctx, vec![combined.get_result_res(ctx)])?;
    Ok(kernel)
}
