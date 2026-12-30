//! The same elements under another shape (`mkg.reshape`).

use common::{Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    identifier::Identifier,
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

/// Errors from building or verifying an `mkg.reshape`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReshapeErr {
    #[error("mkg.reshape cannot prove that {from} and {to} have the same number of elements")]
    ElementCount { from: String, to: String },
    #[error("mkg.reshape must keep the dtype")]
    ChangesDType,
}

// =======================================================================
// ReshapeOp (`mkg.reshape`)
// =======================================================================

/// Gives a tensor another shape. The elements keep their order, where the last dimension varies
/// fastest.
///
/// ```text
/// heads = mkg.reshape (q) : (mkg.tensor <[B, 2048], bf16, gpu:0>) -> (mkg.tensor <[B, 16, 128], bf16, gpu:0>)
/// ```
///
/// [`fuse_attention`](fn@crate::passes::fuse_attention) takes in those around attention. Of the others, no
/// kernel is fused across them, and only the Apple target can compile them, as another view of the same
/// memory.
#[pliron_op(
    name = "mkg.reshape",
    format = "`(` $0 `) : ` typesig",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct ReshapeOp;

impl_no_side_effects!(ReshapeOp);

impl ReshapeOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor, or not provably of as many elements as `shape`.
    pub fn new(ctx: &mut Context, input: Value, shape: Vec<Dim>) -> Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            check(t.shape(), &shape).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        Ok(Self { op })
    }
}

fn check(from: &[Dim], to: &[Dim]) -> std::result::Result<(), ReshapeErr> {
    match (element_count(from), element_count(to)) {
        (Some(a), Some(b)) if a == b => Ok(()),
        _ => Err(ReshapeErr::ElementCount {
            from: fmt_shape(from),
            to: fmt_shape(to),
        }),
    }
}

/// The number of elements as a product of a number and symbols, which are sorted. `None` if the
/// number overflows.
fn element_count(shape: &[Dim]) -> Option<(i64, Vec<&Identifier>)> {
    let mut number: i64 = 1;
    let mut symbols = Vec::new();
    for dim in shape {
        match dim {
            Dim::Static(n) => number = number.checked_mul(*n)?,
            Dim::Symbolic(name) => symbols.push(name),
        }
    }
    symbols.sort();
    Some((number, symbols))
}

impl Verify for ReshapeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if input.dtype() != res.dtype() {
            return verify_err!(loc, ReshapeErr::ChangesDType);
        }
        check(input.shape(), res.shape()).map_err(|e| verify_error!(loc, e))
    }
}
