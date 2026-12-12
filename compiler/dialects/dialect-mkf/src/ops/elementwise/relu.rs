//! Elementwise rectified linear unit (`mkf.relu`).

use pliron::{
    builtin::op_interfaces::{
        OneOpdInterface, OneResultInterface, SameOperandsAndResultType, SameOperandsType,
        SameResultsType,
    },
    context::Context,
    derive::{op_interface_impl, pliron_op},
    op::Op,
    operation::Operation,
    opts::dce::SideEffects,
    r#type::{Typed, TypedHandle},
    value::Value,
};

use crate::{interfaces::ElementwiseOpInterface, types::FieldType};

/// Elementwise rectified linear unit inside an `mkf.kernel`: `relu(x) = max(x, 0)`.
///
/// The result has the exact same [`FieldType`] (axis set and dtype) as the
/// operand, so the type is printed once:
///
/// ```text
/// v1 = mkf.relu (v0) : mkf.field <{d0, d1}, f16>
/// ```
///
/// The op uses `verifier = "succ"` because its interfaces enforce every
/// invariant: one [`FieldType`] operand, one [`FieldType`] result, and identical
/// operand/result types (via [`SameOperandsAndResultType`]).
#[pliron_op(
    name = "mkf.relu",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: FieldType),
    results = (res: FieldType),
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        SameOperandsType,
        SameResultsType,
        SameOperandsAndResultType,
        ElementwiseOpInterface,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct ReluOp;

impl ReluOp {
    /// Creates `relu(value)`. The result reuses `value`'s [`FieldType`].
    ///
    /// The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` is not a [`FieldType`].
    pub fn new(ctx: &mut Context, value: Value) -> pliron::result::Result<Self> {
        let ty: TypedHandle<FieldType> = TypedHandle::from_handle(value.get_type(ctx), ctx)?;
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ty.into()],
            vec![value],
            vec![],
            0,
        );
        Ok(Self { op })
    }
}

#[op_interface_impl]
impl SideEffects for ReluOp {
    fn has_side_effects(&self, _: &Context) -> bool {
        false
    }
}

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
    };

    const FIELD: &str = "mkf.field <{d0, d1}, f16>";

    #[test]
    fn new_builds_relu_and_roundtrips() {
        let ctx = &mut Context::new();
        let field_ty = parse_type(ctx, FIELD);

        let func_ty = FunctionType::get(ctx, vec![field_ty], vec![]);
        let func = FuncOp::new(ctx, Identifier::try_from("f").unwrap(), func_ty);
        let block = func.get_entry_block(ctx);
        let arg = block.deref(ctx).get_argument(0);

        let relu = ReluOp::new(ctx, arg).expect_ok(ctx);
        assert_eq!(relu.get_result_res(ctx).get_type(ctx), field_ty);
        relu.get_operation().insert_at_back(block, ctx);
        relu.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

        let printed = func.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        let parsed_func = Operation::get_op::<FuncOp>(parsed, ctx).expect("a builtin.func");
        let body_ops: Vec<_> = parsed_func.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(body_ops.len(), 1);
        let parsed_relu = Operation::get_op::<ReluOp>(body_ops[0], ctx).expect("an mkf.relu");
        parsed_relu
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .expect_ok(ctx);
        assert_eq!(parsed_relu.get_result_res(ctx).get_type(ctx), field_ty);
    }

    #[test]
    fn new_rejects_non_field_operand() {
        let ctx = &mut Context::new();
        let v = parse_values(ctx, &["builtin.integer si64"]);
        assert!(ReluOp::new(ctx, v[0]).is_err());
    }

    // The op's verifier is `succ`, so these two cases guard its interface list
    // (`SameOperandsAndResultType` and `ElementwiseOpInterface` / operand spec).
    #[test]
    fn verify_rejects_mismatched_and_non_field_types() {
        for (operand, result) in [
            (FIELD, "mkf.field <{d0, d1}, f32>"),
            ("builtin.integer si64", "builtin.integer si64"),
        ] {
            let ctx = &mut Context::new();
            let operands = parse_values(ctx, &[operand]);
            let result = parse_type(ctx, result);
            let op = Operation::new(
                ctx,
                ReluOp::get_concrete_op_info(),
                vec![result],
                operands,
                vec![],
                0,
            );
            assert!(
                op.deref(ctx).verify(ctx).is_err(),
                "should reject relu: {operand} -> {result:?}"
            );
        }
    }
}
