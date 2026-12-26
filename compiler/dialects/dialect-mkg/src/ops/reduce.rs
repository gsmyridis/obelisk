//! Reductions (`mkg.reduce`).

use common::{Combiner, Dim, TypeExt, fmt_shape, impl_no_side_effects};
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

use crate::{
    attributes::{CombinerAttr, DimsAttr},
    interfaces::SingleDeviceInterface,
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.reduce`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReduceErr {
    #[error("mkg.reduce is missing its combiner")]
    MissingCombiner,
    #[error("mkg.reduce needs at least one dimension to reduce")]
    NoDims,
    #[error("mkg.reduce dim {dim} is out of range or repeated")]
    InvalidDim { dim: usize },
    #[error("mkg.reduce result must be {expected} with the operand's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// ReduceOp (`mkg.reduce`)
// =======================================================================

/// Combines the elements of a tensor along `dims` and drops those dimensions.
///
/// ```text
/// v1 = mkg.reduce <add> (v0) dims [1]
///        : (mkg.tensor <[B, 2048], f32, gpu:0>) -> (mkg.tensor <[B], f32, gpu:0>)
/// ```
///
/// The [`Combiner`] says how: `add` sums. It accumulates in the operand's dtype,
/// so widen first: cast a `bf16` operand to `f32` before summing it. The order
/// in which elements are combined is not specified.
#[pliron_op(
    name = "mkg.reduce",
    format = "`<` attr($mkg_reduce_combiner, $CombinerAttr) `> (` $0 `) dims ` attr($reduce_dims, $DimsAttr) ` : ` typesig",
    attributes = (mkg_reduce_combiner: CombinerAttr, reduce_dims: DimsAttr),
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct ReduceOp;

impl_no_side_effects!(ReduceOp);

impl ReduceOp {
    /// Creates `reduce<combiner>(input)` over `dims`. The new op is not inserted
    /// into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor, or if `dims` is empty,
    /// repeats a dimension or names one that does not exist.
    pub fn new(
        ctx: &mut Context,
        combiner: Combiner,
        input: Value,
        dims: Vec<usize>,
    ) -> Result<Self> {
        let dims = DimsAttr::new(dims);
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            let shape = reduced_shape(t.shape(), &dims).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_mkg_reduce_combiner(ctx, CombinerAttr::new(combiner));
        this.set_attr_reduce_dims(ctx, dims);
        Ok(this)
    }

    /// How elements are combined.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn combiner(&self, ctx: &Context) -> Combiner {
        self.get_attr_mkg_reduce_combiner(ctx)
            .expect("mkg.reduce has a combiner")
            .combiner()
    }

    /// The operand dimensions that are reduced away.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_reduce_dims(ctx)
            .expect("mkg.reduce has dims")
            .dims()
            .to_vec()
    }
}

fn reduced_shape(shape: &[Dim], dims: &DimsAttr) -> std::result::Result<Vec<Dim>, ReduceErr> {
    if dims.dims().is_empty() {
        return Err(ReduceErr::NoDims);
    }
    if let Some(dim) = dims.first_invalid(shape.len()) {
        return Err(ReduceErr::InvalidDim { dim });
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter(|(i, _)| !dims.dims().contains(i))
        .map(|(_, d)| d.clone())
        .collect())
}

impl Verify for ReduceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if self.get_attr_mkg_reduce_combiner(ctx).is_none() {
            return verify_err!(loc, ReduceErr::MissingCombiner);
        }
        let Some(dims) = self.get_attr_reduce_dims(ctx) else {
            return verify_err!(loc, ReduceErr::NoDims);
        };
        let expected =
            reduced_shape(input.shape(), &dims).map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != input.dtype() {
            return verify_err!(
                loc,
                ReduceErr::ResultMismatch {
                    expected: fmt_shape(&expected)
                }
            );
        }
        Ok(())
    }
}
