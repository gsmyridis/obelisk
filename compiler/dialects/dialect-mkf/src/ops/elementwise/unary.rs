//! Elementwise ops on one field: `relu`, `silu` and `rsqrt`.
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

// =======================================================================
// ReluOp (`mkf.relu`)
// =======================================================================

/// `relu(x) = max(x, 0)`.
///
/// ```text
/// v1 = mkf.relu (v0) : mkf.field <{d0, d1}, f16>
/// ```
#[pliron_op(
    name = "mkf.relu",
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
pub struct ReluOp;

impl_no_side_effects!(ReluOp);
impl_same_type_unary_op!(ReluOp, FieldType);

// =======================================================================
// SiluOp (`mkf.silu`)
// =======================================================================

/// `silu(x) = x / (1 + exp(-x))`.
///
/// ```text
/// v1 = mkf.silu (v0) : mkf.field <{d0, d1}, bf16>
/// ```
#[pliron_op(
    name = "mkf.silu",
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
pub struct SiluOp;

impl_no_side_effects!(SiluOp);
impl_same_type_unary_op!(SiluOp, FieldType);

// =======================================================================
// RsqrtOp (`mkf.rsqrt`)
// =======================================================================

/// `rsqrt(x) = 1 / sqrt(x)`.
///
/// ```text
/// v1 = mkf.rsqrt (v0) : mkf.field <{d0}, f32>
/// ```
#[pliron_op(
    name = "mkf.rsqrt",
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
pub struct RsqrtOp;

impl_no_side_effects!(RsqrtOp);
impl_same_type_unary_op!(RsqrtOp, FieldType);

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
