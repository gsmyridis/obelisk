//! Reordering dimensions (`mkg.transpose`).

use common::{Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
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

use crate::{attributes::DimsAttr, interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.transpose`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TransposeErr {
    #[error("mkg.transpose is missing `perm`")]
    MissingPerm,
    #[error("mkg.transpose perm has {found} entries for an operand of rank {rank}")]
    PermCount { found: usize, rank: usize },
    #[error("mkg.transpose perm entry {dim} is out of range or repeated")]
    InvalidPerm { dim: usize },
    #[error("mkg.transpose result must be {expected} with the operand's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// TransposeOp (`mkg.transpose`)
// =======================================================================

/// Permutes the dimensions of a tensor: result dimension `i` reads operand
/// dimension `perm[i]`.
///
/// ```text
/// w_t = mkg.transpose (embed) perm [1, 0]
///         : (mkg.tensor <[151936, 2048], bf16, gpu:0>) -> (mkg.tensor <[2048, 151936], bf16, gpu:0>)
/// ```
///
/// A transpose of a parameter runs once:
/// [`split_init`](fn@crate::passes::split_init) moves it out of the graph. Tied
/// embeddings that feed `lm_head` are an example. Otherwise the lowering to
/// `mkf` folds it into the access map of each elementwise op that reads it.
/// For any other reader it becomes a kernel that copies.
#[pliron_op(
    name = "mkg.transpose",
    format = "`(` $0 `) perm ` attr($transpose_perm, $DimsAttr) ` : ` typesig",
    attributes = (transpose_perm: DimsAttr),
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct TransposeOp;

impl_no_side_effects!(TransposeOp);

impl TransposeOp {
    /// Creates `transpose(input, perm)`. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor or `perm` is not a
    /// permutation of its dimensions.
    pub fn new(ctx: &mut Context, input: Value, perm: Vec<usize>) -> Result<Self> {
        let perm = DimsAttr::new(perm);
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            let shape = permuted_shape(t.shape(), &perm).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_transpose_perm(ctx, perm);
        Ok(this)
    }

    /// The operand dimension that each result dimension reads.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn perm(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_transpose_perm(ctx)
            .expect("mkg.transpose has perm")
            .dims()
            .to_vec()
    }
}

fn permuted_shape(shape: &[Dim], perm: &DimsAttr) -> std::result::Result<Vec<Dim>, TransposeErr> {
    if perm.dims().len() != shape.len() {
        return Err(TransposeErr::PermCount {
            found: perm.dims().len(),
            rank: shape.len(),
        });
    }
    if let Some(dim) = perm.first_invalid(shape.len()) {
        return Err(TransposeErr::InvalidPerm { dim });
    }
    Ok(perm.dims().iter().map(|&d| shape[d].clone()).collect())
}

impl Verify for TransposeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let Some(perm) = self.get_attr_transpose_perm(ctx) else {
            return verify_err!(loc, TransposeErr::MissingPerm);
        };
        let expected =
            permuted_shape(input.shape(), &perm).map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != input.dtype() {
            return verify_err!(
                loc,
                TransposeErr::ResultMismatch {
                    expected: fmt_shape(&expected),
                }
            );
        }
        Ok(())
    }
}
