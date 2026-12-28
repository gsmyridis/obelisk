//! Scalar constants (`mkg.const`).

use common::{DType, Device, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::{
        attributes::FPDoubleAttr,
        op_interfaces::{NOpdsInterface, OneResultInterface},
    },
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    verify_err,
};
use thiserror::Error;

use crate::types::TensorType;

// =======================================================================
// Errors
// =======================================================================

/// Errors from verifying an `mkg.const`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConstErr {
    #[error("mkg.const is missing its value")]
    MissingValue,
    #[error("mkg.const must be a rank-0 floating-point tensor")]
    NotAFloatScalar,
}

// =======================================================================
// ConstOp (`mkg.const`)
// =======================================================================

/// A floating-point scalar known at compile time, as a rank-0 tensor.
///
/// ```text
/// eps = mkg.const <1e-6> : mkg.tensor <[], f32, gpu:0>
/// ```
///
/// The value is kept as an `f64` and rounds once to the result dtype when it
/// is used. A [`BroadcastOp`](super::BroadcastOp) gives it a shape.
#[pliron_op(
    name = "mkg.const",
    format = "`<` attr($mkg_const_value, $FPDoubleAttr) `> : ` type($0)",
    attributes = (mkg_const_value: FPDoubleAttr),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
)]
#[derive(Debug)]
pub struct ConstOp;

impl_no_side_effects!(ConstOp);

impl ConstOp {
    /// Creates a rank-0 constant. The new op is not inserted into any block.
    pub fn new(ctx: &mut Context, value: f64, dtype: DType, device: Device) -> Self {
        let ty = TensorType::get(ctx, vec![], dtype, device);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty.into()], vec![], vec![], 0);
        let this = Self { op };
        this.set_attr_mkg_const_value(ctx, FPDoubleAttr::from(value));
        this
    }

    /// The constant's value.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn value(&self, ctx: &Context) -> f64 {
        self.get_attr_mkg_const_value(ctx)
            .expect("mkg.const has a value")
            .clone()
            .into()
    }
}

impl Verify for ConstOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let ty = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if self.get_attr_mkg_const_value(ctx).is_none() {
            return verify_err!(self.loc(ctx), ConstErr::MissingValue);
        }
        if !ty.dtype().is_float() || ty.rank() != 0 {
            return verify_err!(self.loc(ctx), ConstErr::NotAFloatScalar);
        }
        Ok(())
    }
}
