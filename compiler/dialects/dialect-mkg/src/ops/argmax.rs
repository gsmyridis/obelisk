//! Row-wise argmax (`mkg.argmax`).

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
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
    interfaces::{DimRead, GridTile, SingleDeviceInterface, StructuredOpInterface},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.argmax`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ArgmaxErr {
    #[error("mkg.argmax expects a 2D tensor [B, V], got rank {rank}")]
    InputRank { rank: usize },
    #[error("mkg.argmax expects a floating-point input, got {dtype}")]
    InputDType { dtype: DType },
    #[error("mkg.argmax result must be {expected} with dtype si32")]
    ResultMismatch { expected: String },
}

// =======================================================================
// ArgmaxOp (`mkg.argmax`)
// =======================================================================

/// The index of the largest element of each row of a 2D tensor, as `si32`.
///
/// ```text
/// tok = mkg.argmax (logits)
///         : (mkg.tensor <[1, 151936], bf16, gpu:0>) -> (mkg.tensor <[1], si32, gpu:0>)
/// ```
#[pliron_op(
    name = "mkg.argmax",
    format = "`(` $0 `) ` attr_dict ` : ` typesig",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct ArgmaxOp;

impl_no_side_effects!(ArgmaxOp);

#[op_interface_impl]
impl StructuredOpInterface for ArgmaxOp {
    fn grid_tiles(&self, _ctx: &Context) -> Vec<GridTile> {
        vec![GridTile::Any]
    }

    fn operand_reads(&self, _ctx: &Context, _operand: usize) -> Vec<DimRead> {
        vec![DimRead::Axis(0), DimRead::Whole]
    }
}

impl ArgmaxOp {
    /// Creates `argmax(input)` along the last dimension. The new op is not inserted into any
    /// block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a 2D floating-point tensor.
    pub fn new(ctx: &mut Context, input: Value) -> Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            let shape = result_shape(t.shape(), t.dtype()).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, DType::SI32, t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        Ok(Self { op })
    }
}

/// The shape of the result, if the operand is legal.
fn result_shape(shape: &[Dim], dtype: DType) -> std::result::Result<Vec<Dim>, ArgmaxErr> {
    if shape.len() != 2 {
        return Err(ArgmaxErr::InputRank { rank: shape.len() });
    }
    if !dtype.is_float() {
        return Err(ArgmaxErr::InputDType { dtype });
    }
    Ok(vec![shape[0].clone()])
}

impl Verify for ArgmaxOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let expected = result_shape(input.shape(), input.dtype())
            .map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != DType::SI32 {
            return verify_err!(
                loc,
                ArgmaxErr::ResultMismatch {
                    expected: fmt_shape(&expected),
                }
            );
        }
        Ok(())
    }
}
