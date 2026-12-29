//! Products of a vector and a matrix, one per batch element (`mkg.vecmat`).

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::{op_interface_impl, pliron_op},
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    interfaces::{ProductOpInterface, SingleDeviceInterface},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.vecmat`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VecmatErr {
    #[error("mkg.vecmat expects vectors [.., K] and matrices [.., K, N], got {lhs} and {rhs}")]
    ShapeMismatch { lhs: String, rhs: String },
    #[error("mkg.vecmat result must have shape {expected}")]
    ResultMismatch { expected: String },
}

// =======================================================================
// VecmatOp (`mkg.vecmat`)
// =======================================================================

/// Multiplies each vector of `lhs` by a matrix of its own: `[.., K] x [.., K, N] -> [.., N]`.
///
/// It differs from an [`mkg.matmul`](super::MatmulOp), where all rows of a batch element share one
/// matrix. NumPy has the same operation under the same name, but broadcasts the leading dimensions.
/// Here they must be equal, and a front end adds an [`mkg.broadcast`](super::BroadcastOp).
///
/// ```text
/// // each row b is multiplied by the matrices of the experts that it selects
/// y = mkg.vecmat (xs, we)
///       : (mkg.tensor <[B, 4, 2880], bf16, gpu:0>, mkg.tensor <[B, 4, 2880, 2880], bf16, gpu:0>)
///         -> (mkg.tensor <[B, 4, 2880], bf16, gpu:0>)
/// ```
#[pliron_op(
    name = "mkg.vecmat",
    format = "`(` operands(CharSpace(`,`)) `) : ` typesig",
    operands = (lhs: TensorType, rhs: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct VecmatOp;

impl_no_side_effects!(VecmatOp);

#[op_interface_impl]
impl ProductOpInterface for VecmatOp {
    fn with_operands(
        &self,
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        dtype: DType,
    ) -> Result<Ptr<Operation>> {
        Ok(Self::new(ctx, lhs, rhs, dtype)?.get_operation())
    }
}

impl VecmatOp {
    /// Creates the op. The result has dtype `result_dtype`. The new op is not inserted into any
    /// block.
    ///
    /// # Errors
    ///
    /// Returns an error if the operands are not tensors of the shapes that the op's documentation
    /// asks for.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_dtype: DType) -> Result<Self> {
        let res_ty = {
            let l = TensorType::of_value(ctx, lhs)?;
            let r = TensorType::of_value(ctx, rhs)?;
            let shape = result_shape(l.shape(), r.shape()).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, result_dtype, l.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![lhs, rhs], vec![], 0);
        Ok(Self { op })
    }
}

/// The shape of the result, if the operands are legal.
fn result_shape(lhs: &[Dim], rhs: &[Dim]) -> std::result::Result<Vec<Dim>, VecmatErr> {
    match (lhs, rhs) {
        ([.., _], [vectors @ .., n]) if vectors == lhs => {
            let batch = &lhs[..lhs.len() - 1];
            Ok(batch.iter().chain([n]).cloned().collect())
        }
        _ => Err(VecmatErr::ShapeMismatch {
            lhs: fmt_shape(lhs),
            rhs: fmt_shape(rhs),
        }),
    }
}

impl Verify for VecmatOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let lhs = TensorType::of_value(ctx, self.get_operand_lhs(ctx))?;
        let rhs = TensorType::of_value(ctx, self.get_operand_rhs(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let expected =
            result_shape(lhs.shape(), rhs.shape()).map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() {
            let expected = fmt_shape(&expected);
            return verify_err!(loc, VecmatErr::ResultMismatch { expected });
        }
        Ok(())
    }
}
