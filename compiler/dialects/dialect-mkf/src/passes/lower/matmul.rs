//! Lowering of `mkg.matmul`, and the choice of its accumulation dtype.

use common::{DType, Dim, TypeExt};
use dialect_mkg::{ops::MatmulOp as MkgMatmulOp, types::TensorType};
use pliron::{context::Context, input_err_noloc, op::Op, result::Result, r#type::Typed};

use super::{
    LowerErr, LowerOptions, first_axes,
    views::{broadcast_entry, resolve_transposes},
};
use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::AxisSet,
    ops::{CastOp, ContractOp, KernelOp},
};

impl LowerOptions {
    /// Picks the dtype an `mkg.matmul` sums its products in. The sum is cast to
    /// `res_dtype` once, at the end.
    ///
    /// It is no narrower than the operands or the result: summing 4096 `f32` products
    /// in `f16`, or `si8` products in `si8`, would overflow long before that cast.
    pub fn accum_dtype_for(&self, input_dtype: DType, res_dtype: DType) -> DType {
        use DType::*;
        match (input_dtype, res_dtype) {
            (F16 | BF16 | F8E4M3FN | F8E5M2 | F32 | F64, F64) | (F64, _) => F64,
            (F16 | BF16 | F8E4M3FN | F8E5M2, _) => self.low_precision_accum,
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
    if lhs_ty.dtype() != rhs_ty.dtype() {
        return input_err_noloc!(LowerErr::MixedMatmulInputDtypes {
            lhs: lhs_ty.dtype(),
            rhs: rhs_ty.dtype(),
        });
    }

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
    let (lhs, lhs_map) = resolve_transposes(ctx, lhs, lhs_map);
    let (rhs, rhs_map) = resolve_transposes(ctx, rhs, rhs_map);
    let res_map = written.iter().copied().map(AccessEntry::Axis).collect();

    let kernel = KernelOp::new(
        ctx,
        vec![lhs, rhs],
        vec![res.get_type(ctx)],
        AccessesAttr::new(vec![AccessMap::new(lhs_map)?, AccessMap::new(rhs_map)?]),
        AccessesAttr::new(vec![AccessMap::new(res_map)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let (a, b) = {
        let body = body.deref(ctx);
        (body.get_argument(0), body.get_argument(1))
    };
    let accum_dtype = opts.accum_dtype_for(lhs_ty.dtype(), res_ty.dtype());
    let contract = ContractOp::new(ctx, a, b, AxisSet::singleton(k), accum_dtype)?;
    contract.get_operation().insert_at_back(body, ctx);
    let mut yielded = contract.get_result_res(ctx);
    if accum_dtype != res_ty.dtype() {
        let cast = CastOp::new(ctx, yielded, res_ty.dtype())?;
        cast.get_operation().insert_at_back(body, ctx);
        yielded = cast.get_result_res(ctx);
    }
    kernel.set_yield(ctx, vec![yielded])?;
    Ok(kernel)
}
