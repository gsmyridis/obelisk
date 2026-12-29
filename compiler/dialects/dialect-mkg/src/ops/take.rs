//! A tensor read at positions along its first dimension (`mkg.take`).

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.take`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TakeErr {
    #[error("mkg.take needs a tensor with at least one dimension")]
    ScalarInput,
    #[error("mkg.take indices must be 32- or 64-bit integers, got {dtype}")]
    IndicesDType { dtype: DType },
    #[error("mkg.take result must be {expected} with the input's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// TakeOp (`mkg.take`)
// =======================================================================

/// Selects slices along the first dimension, like `input[indices]` in NumPy: the result has the
/// dimensions of `indices` and then those of `input` without its first. An index outside of the
/// input is not checked.
///
/// ```text
/// // for each row b, the weights of the 4 experts that it selects
/// we = mkg.take (w, ids)
///        : (mkg.tensor <[32, 2880, 2880], bf16, gpu:0>, mkg.tensor <[B, 4], si32, gpu:0>)
///          -> (mkg.tensor <[B, 4, 2880, 2880], bf16, gpu:0>)
/// ```
///
/// Like an [`mkg.broadcast`](super::BroadcastOp), it is never materialised: the kernel that reads
/// the result reads `input` at positions that come from `indices`. An
/// [`mkg.gather`](super::GatherOp) is the op that copies rows.
#[pliron_op(
    name = "mkg.take",
    format = "`(` $0 `, ` $1 `) : ` typesig",
    operands = (input: TensorType, indices: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct TakeOp;

impl_no_side_effects!(TakeOp);

impl TakeOp {
    /// Creates `input[indices]`. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand is not a tensor, `input` has no dimension, or `indices` does
    /// not hold 32- or 64-bit integers.
    pub fn new(ctx: &mut Context, input: Value, indices: Value) -> Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            let idx = TensorType::of_value(ctx, indices)?;
            let shape = result_shape(t.shape(), idx.shape(), idx.dtype())
                .map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let operands = vec![input, indices];
        let op = Operation::new(ctx, info, vec![res_ty.into()], operands, vec![], 0);
        Ok(Self { op })
    }
}

/// The shape of the result, if the operands are legal.
fn result_shape(
    input: &[Dim],
    indices: &[Dim],
    dtype: DType,
) -> std::result::Result<Vec<Dim>, TakeErr> {
    let [_, slice @ ..] = input else {
        return Err(TakeErr::ScalarInput);
    };
    if !dtype.is_index() {
        return Err(TakeErr::IndicesDType { dtype });
    }
    Ok([indices, slice].concat())
}

impl Verify for TakeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let indices = TensorType::of_value(ctx, self.get_operand_indices(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let expected = result_shape(input.shape(), indices.shape(), indices.dtype())
            .map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != input.dtype() {
            let expected = fmt_shape(&expected);
            return verify_err!(loc, TakeErr::ResultMismatch { expected });
        }
        Ok(())
    }
}
