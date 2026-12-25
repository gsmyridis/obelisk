//! Explicit dtype conversion (`mkg.cast`).

use common::{DType, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    value::Value,
    verify_err,
};

use super::ElementwiseErr;
use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// CastOp (`mkg.cast`)
// =======================================================================

/// Converts every element to the result's dtype, rounding to nearest.
///
/// All rounding in a graph is visible as a `cast` or as an op whose result has
/// a low-precision dtype, so a rewrite can see exactly what it reorders.
///
/// ```text
/// v1 = mkg.cast (v0) : (mkg.tensor <[B, 2048], bf16, gpu:0>)
///                   -> (mkg.tensor <[B, 2048], f32, gpu:0>)
/// ```
#[pliron_op(
    name = "mkg.cast",
    format = "`(` $0 `) : ` typesig",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct CastOp;

impl_no_side_effects!(CastOp);

impl CastOp {
    /// Creates `cast(input) -> dtype`. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor.
    pub fn new(ctx: &mut Context, input: Value, dtype: DType) -> pliron::result::Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            TensorType::get(ctx, t.shape().to_vec(), dtype, t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        Ok(Self { op })
    }
}

impl Verify for CastOp {
    fn verify(&self, ctx: &Context) -> pliron::result::Result<()> {
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if input.shape() != res.shape() {
            return verify_err!(self.loc(ctx), ElementwiseErr::CastChangesShape);
        }
        Ok(())
    }
}
