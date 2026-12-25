//! Scalar constants inside an `mkf.kernel` (`mkf.const`).

use common::{DType, TypeExt, impl_no_side_effects};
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

use crate::{axis::AxisSet, interfaces::ElementwiseOpInterface, types::FieldType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from verifying an `mkf.const`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConstErr {
    #[error("mkf.const is missing its value")]
    MissingValue,
    #[error("mkf.const must have a floating-point dtype")]
    NonFloat,
}

// =======================================================================
// ConstOp (`mkf.const`)
// =======================================================================

/// A scalar known at compile time. It has no axes, so it broadcasts to
/// anything.
///
/// ```text
/// eps = mkf.const <1e-6> : mkf.field <{}, f32>
/// ```
#[pliron_op(
    name = "mkf.const",
    format = "`<` attr($mkf_const_value, $FPDoubleAttr) `> : ` type($0)",
    attributes = (mkf_const_value: FPDoubleAttr),
    results = (res: FieldType),
    interfaces = [NOpdsInterface<0>, OneResultInterface, ElementwiseOpInterface],
)]
#[derive(Debug)]
pub struct ConstOp;

impl_no_side_effects!(ConstOp);

impl ConstOp {
    /// Creates a constant. The new op is not inserted into any block.
    pub fn new(ctx: &mut Context, value: f64, dtype: DType) -> Self {
        let ty = FieldType::get(ctx, AxisSet::EMPTY, dtype).into();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![], vec![], 0);
        let this = Self { op };
        this.set_attr_mkf_const_value(ctx, FPDoubleAttr::from(value));
        this
    }

    /// The constant's value.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn value(&self, ctx: &Context) -> f64 {
        self.get_attr_mkf_const_value(ctx)
            .expect("mkf.const has a value")
            .clone()
            .into()
    }
}

impl Verify for ConstOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_mkf_const_value(ctx).is_none() {
            return verify_err!(self.loc(ctx), ConstErr::MissingValue);
        }
        if !FieldType::of_value(ctx, self.get_result_res(ctx))?
            .dtype()
            .is_float()
        {
            return verify_err!(self.loc(ctx), ConstErr::NonFloat);
        }
        Ok(())
    }
}
