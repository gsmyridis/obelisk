//! `mkf.reduce`: reductions of one field.

use common::{Combiner, DType, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{AxisSetAttr, CombinerAttr},
    axis::AxisSet,
    interfaces::ReduceOpInterface,
    types::FieldType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from verifying an `mkf.reduce`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReduceErr {
    #[error("mkf.reduce is missing its combiner")]
    MissingCombiner,
    #[error("mkf.reduce accumulates in its operand's dtype ({input}), got {result}")]
    DTypeMismatch { input: DType, result: DType },
}

// =======================================================================
// ReduceOp (`mkf.reduce`)
// =======================================================================

/// Combines the elements of a field over `reduce_axes`. With `add`,
/// `res[..] = sum_{reduce_axes} input[..]`.
///
/// ```text
/// v1 = mkf.reduce <add> (v0) reduce {d2} : mkf.field <{d0}, f32>
/// ```
///
/// The accumulation dtype is the operand's dtype, so summing `f16` in `f32` needs an `mkf.cast`
/// in front. A schedule may split the reduction into tiles and combine the partial results in
/// any order.
#[pliron_op(
    name = "mkf.reduce",
    format = "`<` attr($mkf_reduce_combiner, $CombinerAttr) `> (` $0 `) reduce ` attr($reduce_axes, $AxisSetAttr) ` : ` type($0)",
    attributes = (mkf_reduce_combiner: CombinerAttr),
    operands = (input: FieldType),
    results = (res: FieldType),
    interfaces = [OneOpdInterface, OneResultInterface, ReduceOpInterface],
)]
#[derive(Debug)]
pub struct ReduceOp;

impl_no_side_effects!(ReduceOp);

impl ReduceOp {
    /// Creates `reduce<combiner>(input) reduce axes`. The new op is not inserted
    /// into any block. The verifier checks that `axes` is a non-empty part of
    /// the operand's axes.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a [`FieldType`].
    pub fn new(ctx: &mut Context, combiner: Combiner, input: Value, axes: AxisSet) -> Result<Self> {
        let (kept, dtype) = {
            let field = FieldType::of_value(ctx, input)?;
            (field.axes().difference(axes), field.dtype())
        };
        let ty = FieldType::get(ctx, kept, dtype).into();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_mkf_reduce_combiner(ctx, CombinerAttr::new(combiner));
        this.set_reduced_axes(ctx, axes);
        Ok(this)
    }

    /// How elements are combined.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn combiner(&self, ctx: &Context) -> Combiner {
        self.get_attr_mkf_reduce_combiner(ctx)
            .expect("mkf.reduce has a combiner")
            .combiner()
    }
}

impl Verify for ReduceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_mkf_reduce_combiner(ctx).is_none() {
            return verify_err!(self.loc(ctx), ReduceErr::MissingCombiner);
        }
        let input = FieldType::of_value(ctx, self.get_operand_input(ctx))?.dtype();
        let result = FieldType::of_value(ctx, self.get_result_res(ctx))?.dtype();
        if input != result {
            return verify_err!(self.loc(ctx), ReduceErr::DTypeMismatch { input, result });
        }
        Ok(())
    }
}
