//! `mkf.cast`: dtype conversion.

use common::{DType, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    value::Value,
};

use crate::{interfaces::ElementwiseOpInterface, types::FieldType};

// =======================================================================
// CastOp (`mkf.cast`)
// =======================================================================

/// Converts every element of a field to the result's dtype and keeps its axes.
///
/// ```text
/// v1 = mkf.cast (v0) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
/// ```
///
/// No other op rounds to a narrower dtype on its own. Where rounding happens is therefore fixed
/// in the IR, and neither fusion nor a schedule can move it (criterion 2 in `CLAUDE.md`).
///
/// The interfaces check everything there is to check, so the verifier is `succ`. A cast to the
/// operand's own dtype is legal.
#[pliron_op(
    name = "mkf.cast",
    format = "`(` $0 `) : ` typesig",
    operands = (input: FieldType),
    results = (res: FieldType),
    interfaces = [OneOpdInterface, OneResultInterface, ElementwiseOpInterface],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct CastOp;

impl_no_side_effects!(CastOp);

impl CastOp {
    /// Creates a cast of `input` to `dtype`. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a [`FieldType`].
    pub fn new(ctx: &mut Context, input: Value, dtype: DType) -> pliron::result::Result<Self> {
        let axes = FieldType::of_value(ctx, input)?.axes();
        let res_ty = FieldType::get(ctx, axes, dtype);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        Ok(Self { op })
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_type, parse_values};
    use pliron::common_traits::Verify;

    /// The verifier is `succ`, so this guards the interface list: without
    /// `ElementwiseOpInterface` a cast could drop an axis.
    #[test]
    fn verify_rejects_a_change_of_axes() {
        let ctx = &mut Context::new();
        let operands = parse_values(ctx, &["mkf.field <{d0, d1}, f32>"]);
        let results = vec![parse_type(ctx, "mkf.field <{d0}, f16>")];
        let info = CastOp::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        assert!(op.deref(ctx).verify(ctx).is_err());
    }
}
