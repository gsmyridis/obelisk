//! Lowering of `mkg.matmul` and `mkg.vecmat`, and the choice of its accumulation dtype.

use common::{DType, Dim, TypeExt};
use dialect_mkg::{
    ops::{MatmulOp as MkgMatmulOp, VecmatOp},
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
};

use super::{
    LowerErr, LowerOptions, check_covered, first_axes, unsupported,
    views::{ViewSource, broadcast_entry, resolve_views},
};
use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::{AxisId, AxisSet},
    ops::{CastOp, ContractOp, KernelOp},
    passes::index_or_push,
};

impl LowerOptions {
    /// Picks the dtype a matrix product sums its products in. The sum is cast to
    /// `res_dtype` once, at the end.
    ///
    /// It is no narrower than the operands or the result: summing 4096 `f32` products
    /// in `f16`, or `si8` products in `si8`, would overflow long before that cast.
    pub fn accum_dtype_for(&self, input_dtype: DType, res_dtype: DType) -> DType {
        use DType::*;
        match (input_dtype, res_dtype) {
            (F16 | BF16 | F8E4M3FN | F8E5M2 | MXFP4 | F32 | F64, F64) | (F64, _) => F64,
            (F16 | BF16 | F8E4M3FN | F8E5M2 | MXFP4, _) => self.low_precision_accum,
            (F32, _) => F32,
            (SI8 | SI16 | SI32, SI64 | UI64 | F64) | (SI64, _) => SI64,
            (SI8 | SI16 | SI32, _) => SI32,
            (UI8 | UI16 | UI32, SI64 | UI64 | F64) | (UI64, _) => UI64,
            (UI8 | UI16 | UI32, _) => UI32,
            (Bool, _) => res_dtype,
        }
    }
}

/// Lowers `mkg.matmul` to a kernel that holds one `mkf.contract`, and an `mkf.cast` if the
/// accumulation dtype is not the result's.
///
/// The axes are the batch dimensions first, then the rows `m`, the columns `n`, and last the
/// reduced dimension `k`. A vector operand has no `m` or no `n`:
///
/// ```text
/// [M, K] @ [K, N]         ->  in [[d0, d2], [d2, d1]],         out [[d0, d1]]
/// [H, M, K] @ [1, K, N]   ->  in [[d0, d1, d3], [0, d3, d2]],  out [[d0, d1, d2]]
/// [K] @ [K, N]            ->  in [[d1], [d1, d0]],             out [[d0]]
/// ```
///
/// `k` is an axis even when its size is 1, because an `mkf.contract` has to reduce something.
pub(super) fn lower_matmul(
    ctx: &mut Context,
    matmul: MkgMatmulOp,
    opts: &LowerOptions,
) -> Result<KernelOp> {
    let (lhs, rhs) = (matmul.get_operand_lhs(ctx), matmul.get_operand_rhs(ctx));
    let res = matmul.get_result_res(ctx);
    let lhs_ty = (*TensorType::of_value(ctx, lhs)?).clone();
    let rhs_ty = (*TensorType::of_value(ctx, rhs)?).clone();
    let res_ty = (*TensorType::of_value(ctx, res)?).clone();
    // Every dimension of the result has an axis, and `k` comes after them.
    let axes = first_axes(res_ty.rank() + 1)?;
    let (&k, written) = axes.split_last().expect("there is at least `k`");
    let num_matrix_dims = usize::from(lhs_ty.rank() >= 2) + usize::from(rhs_ty.rank() >= 2);
    let (batch, matrix) = written.split_at(res_ty.rank() - num_matrix_dims);
    // Batch dimensions are aligned at the right, so a shorter operand lacks the first ones.
    let batch_entries = |shape: &[Dim]| -> Vec<AccessEntry> {
        let rank = shape.len().saturating_sub(2);
        let skipped = batch.len() - rank;
        (0..rank)
            .map(|i| {
                let axis = AccessEntry::Axis(batch[skipped + i]);
                broadcast_entry(&shape[i], &res_ty.shape()[skipped + i], axis)
            })
            .collect()
    };
    let mut lhs_map = batch_entries(lhs_ty.shape());
    if lhs_ty.rank() >= 2 {
        lhs_map.push(AccessEntry::Axis(matrix[0]));
    }
    lhs_map.push(AccessEntry::Axis(k));
    let mut rhs_map = batch_entries(rhs_ty.shape());
    rhs_map.push(AccessEntry::Axis(k));
    if rhs_ty.rank() >= 2 {
        rhs_map.push(AccessEntry::Axis(matrix[num_matrix_dims - 1]));
    }
    let op = matmul.get_operation();
    contraction_kernel(ctx, op, [lhs_map, rhs_map], written, k, opts)
}

/// Lowers `mkg.vecmat` like a matmul. Its two operands share all batch axes:
///
/// ```text
/// [B, S, K] x [B, S, K, N]  ->  in [[d0, d1, d3], [d0, d1, d3, d2]],  out [[d0, d1, d2]]
/// ```
pub(super) fn lower_vecmat(
    ctx: &mut Context,
    vecmat: VecmatOp,
    opts: &LowerOptions,
) -> Result<KernelOp> {
    let rank = TensorType::of_value(ctx, vecmat.get_result_res(ctx))?.rank();
    let axes = first_axes(rank + 1)?;
    let (&k, written) = axes.split_last().expect("there is at least `k`");
    let (&n, batch) = written.split_last().expect("a verified result has `N`");
    let with_batch = |last: &[AxisId]| -> Vec<AccessEntry> {
        let axes = batch.iter().chain(last).copied();
        axes.map(AccessEntry::Axis).collect()
    };
    let maps = [with_batch(&[k]), with_batch(&[k, n])];
    contraction_kernel(ctx, vecmat.get_operation(), maps, written, k, opts)
}

/// The kernel for `op`, which sums the products of its two operands over `k`. `maps` is what indexes
/// each operand, and `written` what indexes the result.
fn contraction_kernel(
    ctx: &mut Context,
    op: Ptr<Operation>,
    maps: [Vec<AccessEntry>; 2],
    written: &[AxisId],
    k: AxisId,
    opts: &LowerOptions,
) -> Result<KernelOp> {
    let res_ty = op.deref(ctx).get_result(0).get_type(ctx);
    let res_dtype = TensorType::of_value(ctx, op.deref(ctx).get_result(0))?.dtype();
    let operands = [0, 1].map(|i| op.deref(ctx).get_operand(i));
    let lhs_dtype = TensorType::of_value(ctx, operands[0])?.dtype();
    let rhs_dtype = TensorType::of_value(ctx, operands[1])?.dtype();
    if !lhs_dtype.multiplies(rhs_dtype) {
        return input_err_noloc!(LowerErr::MixedMatmulInputDtypes {
            lhs: lhs_dtype,
            rhs: rhs_dtype,
        });
    }

    let mut inputs: Vec<(Value, AccessMap)> = Vec::new();
    let mut factors = Vec::with_capacity(2);
    for (value, map) in operands.into_iter().zip(maps) {
        let ViewSource::Tensor(value, map) = resolve_views(ctx, value, map, &mut inputs)? else {
            return unsupported(ctx, op);
        };
        factors.push(index_or_push(&mut inputs, (value, map)));
    }
    check_covered(ctx, op, written, &inputs)?;
    let (values, in_maps) = inputs.into_iter().unzip();
    let res_map = written.iter().copied().map(AccessEntry::Axis).collect();

    let kernel = KernelOp::new(
        ctx,
        values,
        vec![res_ty],
        AccessesAttr::new(in_maps),
        AccessesAttr::new(vec![AccessMap::new(res_map)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let [a, b] = [factors[0], factors[1]].map(|i| body.deref(ctx).get_argument(i));
    let accum_dtype = opts.accum_dtype_for(lhs_dtype, res_dtype);
    let contract = ContractOp::new(ctx, a, b, AxisSet::singleton(k), accum_dtype)?;
    contract.get_operation().insert_at_back(body, ctx);
    let mut yielded = contract.get_result_res(ctx);
    if accum_dtype != res_dtype {
        let cast = CastOp::new(ctx, yielded, res_dtype)?;
        cast.get_operation().insert_at_back(body, ctx);
        yielded = cast.get_result_res(ctx);
    }
    kernel.set_yield(ctx, vec![yielded])?;
    Ok(kernel)
}
