//! Explicit elementwise dtype conversion (`mkf.cast`).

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

/// Explicit elementwise dtype conversion inside an `mkf.kernel`.
///
/// Converts every element of a [`FieldType`] to `res`'s [`DType`] while
/// preserving its axis set:
///
/// ```text
/// v1 = mkf.cast (v0) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>)
/// ```
///
/// Every widening or narrowing boundary in `mkf` is represented by an explicit
/// `mkf.cast` so floating-point rounding order stays fixed across fusion and
/// scheduling (Criterion 2). Same-dtype casts (e.g. `f16 -> f16`) are permitted
/// so lowering stays uniform.
///
/// Verification is handled entirely by `OneOpdInterface`, `OneResultInterface`,
/// and [`ElementwiseOpInterface`], which check that operand and result are
/// [`FieldType`]s with identical [`AxisSet`](crate::axis::AxisSet)s.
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
    /// Creates `cast(input) -> dtype`, keeping `input`'s axis set.
    ///
    /// The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a [`FieldType`].
    pub fn new(ctx: &mut Context, input: Value, dtype: DType) -> pliron::result::Result<Self> {
        let axes = FieldType::of_value(ctx, input)?.axes();
        let res_ty = FieldType::get(ctx, axes, dtype);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![res_ty.into()],
            vec![input],
            vec![],
            0,
        );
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
    use pliron::{
        builtin::{ops::FuncOp, types::FunctionType},
        common_traits::Verify,
        identifier::Identifier,
        parsable::parse_from_str,
        printable::Printable,
        result::ExpectOk,
        r#type::Typed,
    };

    #[test]
    fn new_builds_cast_and_roundtrips() {
        let ctx = &mut Context::new();
        let in_ty = parse_type(ctx, "mkf.field <{d0, d1}, f32>");
        let out_ty = parse_type(ctx, "mkf.field <{d0, d1}, f16>");

        let func_ty = FunctionType::get(ctx, vec![in_ty], vec![]);
        let func = FuncOp::new(ctx, Identifier::try_from("f").unwrap(), func_ty);
        let block = func.get_entry_block(ctx);
        let arg = block.deref(ctx).get_argument(0);

        let cast = CastOp::new(ctx, arg, DType::F16).expect_ok(ctx);
        assert_eq!(cast.get_result_res(ctx).get_type(ctx), out_ty);
        cast.get_operation().insert_at_back(block, ctx);
        cast.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let printed = func.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        let parsed_func = Operation::get_op::<FuncOp>(parsed, ctx).expect("a builtin.func");
        let body_ops: Vec<_> = parsed_func.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(body_ops.len(), 1);
        let parsed_cast = Operation::get_op::<CastOp>(body_ops[0], ctx).expect("an mkf.cast");
        parsed_cast
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .expect_ok(ctx);
        assert_eq!(parsed_cast.get_result_res(ctx).get_type(ctx), out_ty);
    }

    #[test]
    fn new_rejects_non_field_operand() {
        let ctx = &mut Context::new();
        let v = parse_values(ctx, &["builtin.integer si64"]);
        assert!(CastOp::new(ctx, v[0], DType::F16).is_err());
    }

    #[test]
    fn verify_rejects_mismatched_axes_and_non_field_types() {
        for (operand, result) in [
            // Guards ElementwiseOpInterface on CastOp (`verifier = "succ"`).
            ("mkf.field <{d0, d1}, f32>", "mkf.field <{d0}, f16>"),
            // Non-field operand and result.
            ("builtin.integer si64", "builtin.integer si64"),
        ] {
            let ctx = &mut Context::new();
            let operands = parse_values(ctx, &[operand]);
            let result = parse_type(ctx, result);
            let op = Operation::new(
                ctx,
                CastOp::get_concrete_op_info(),
                vec![result],
                operands,
                vec![],
                0,
            );
            assert!(
                op.deref(ctx).verify(ctx).is_err(),
                "should reject cast: {operand} -> {result:?}"
            );
        }
    }
}
