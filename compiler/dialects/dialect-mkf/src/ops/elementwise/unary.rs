//! Elementwise ops on one field: `relu`, `silu`, `sigmoid` and `rsqrt`.
//!
//! Operand and result have the same type, so the type is printed once. The ops say
//! `verifier = "succ"` because their interfaces already check everything: one operand, one
//! result, both of the same field type.

use common::{impl_no_side_effects, impl_same_type_unary_op};
use pliron::{
    builtin::op_interfaces::{
        OneOpdInterface, OneResultInterface, SameOperandsAndResultType, SameOperandsType,
        SameResultsType,
    },
    derive::pliron_op,
};

use crate::{interfaces::ElementwiseOpInterface, types::FieldType};

macro_rules! unary_op {
    ($(#[$doc:meta])* $op:ident = $name:literal) => {
        $(#[$doc])*
        #[pliron_op(
            name = $name,
            format = "`(` $0 `) : ` type($0)",
            operands = (input: FieldType),
            results = (res: FieldType),
            interfaces = [
                OneOpdInterface, OneResultInterface, SameOperandsType, SameResultsType,
                SameOperandsAndResultType, ElementwiseOpInterface,
            ],
            verifier = "succ"
        )]
        #[derive(Debug)]
        pub struct $op;

        impl_no_side_effects!($op);
        impl_same_type_unary_op!($op, FieldType);
    };
}

unary_op! {
    /// `relu(x) = max(x, 0)`.
    ///
    /// ```text
    /// v1 = mkf.relu (v0) : mkf.field <{d0, d1}, f16>
    /// ```
    ReluOp = "mkf.relu"
}

unary_op! {
    /// `silu(x) = x / (1 + exp(-x))`.
    ///
    /// ```text
    /// v1 = mkf.silu (v0) : mkf.field <{d0, d1}, bf16>
    /// ```
    SiluOp = "mkf.silu"
}

unary_op! {
    /// The logistic function `sigmoid(x) = 1 / (1 + exp(-x))`.
    ///
    /// ```text
    /// v1 = mkf.sigmoid (v0) : mkf.field <{d0, d1}, bf16>
    /// ```
    SigmoidOp = "mkf.sigmoid"
}

unary_op! {
    /// `rsqrt(x) = 1 / sqrt(x)`.
    ///
    /// ```text
    /// v1 = mkf.rsqrt (v0) : mkf.field <{d0}, f32>
    /// ```
    RsqrtOp = "mkf.rsqrt"
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_type, parse_values};
    use pliron::{common_traits::Verify, context::Context, op::Op, operation::Operation};

    /// The verifier is `succ`, so the interface list is all there is to check. Catches an
    /// interface dropped from it: the first case needs `SameOperandsAndResultType`, the second
    /// needs `ElementwiseOpInterface`.
    #[test]
    fn verify_rejects_a_dtype_change_and_non_fields() {
        for (operand, result) in [
            ("mkf.field <{d0, d1}, f16>", "mkf.field <{d0, d1}, f32>"),
            ("builtin.integer si64", "builtin.integer si64"),
        ] {
            for info in [
                ReluOp::get_concrete_op_info(),
                SiluOp::get_concrete_op_info(),
                RsqrtOp::get_concrete_op_info(),
            ] {
                let ctx = &mut Context::new();
                let operands = parse_values(ctx, &[operand]);
                let results = vec![parse_type(ctx, result)];
                let op = Operation::new(ctx, info, results, operands, vec![], 0);
                assert!(
                    op.deref(ctx).verify(ctx).is_err(),
                    "should reject {}: {operand} -> {result}",
                    Operation::get_opid(op, ctx)
                );
            }
        }
    }
}
