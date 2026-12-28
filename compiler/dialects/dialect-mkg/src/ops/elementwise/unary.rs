//! Elementwise ops on one tensor: `relu`, `silu` and `rsqrt`.

use common::{impl_no_side_effects, impl_same_type_unary_op};
use pliron::{
    builtin::op_interfaces::{
        OneOpdInterface, OneResultInterface, SameOperandsAndResultType, SameOperandsType,
        SameResultsType,
    },
    derive::pliron_op,
};

use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// ReluOp (`mkg.relu`)
// =======================================================================

/// Rectified linear unit, applied to each element: `relu(x) = max(x, 0)`.
///
/// The result has exactly the operand's type: the same shape, dtype and
/// device. Because the two always agree, the type is printed once:
///
/// ```text
/// v3 = mkg.relu (v2) : mkg.tensor <[B, 4096], f16, gpu:0>
/// ```
///
/// Any shape is accepted, including rank 0 and symbolic dimensions, and so is
/// any dtype.
///
/// The op has no hand-written verifier. Its interfaces check everything: one
/// tensor operand, one tensor result, and both of the same type.
#[pliron_op(
    name = "mkg.relu",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [
        OneOpdInterface, OneResultInterface, SingleDeviceInterface,
        SameOperandsType, SameResultsType, SameOperandsAndResultType,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct ReluOp;

impl_no_side_effects!(ReluOp);
impl_same_type_unary_op!(ReluOp, TensorType);

// =======================================================================
// SiluOp (`mkg.silu`)
// =======================================================================

/// Sigmoid linear unit `silu(x) = x * sigmoid(x) = x / (1 + exp(-x))`.
///
/// Not homogeneous: `silu(c * x) != c * silu(x)`, so no scale may be moved
/// past it.
///
/// ```text
/// v1 = mkg.silu (v0) : mkg.tensor <[B, 6144], bf16, gpu:0>
/// ```
#[pliron_op(
    name = "mkg.silu",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [
        OneOpdInterface, OneResultInterface, SingleDeviceInterface,
        SameOperandsType, SameResultsType, SameOperandsAndResultType,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct SiluOp;

impl_no_side_effects!(SiluOp);
impl_same_type_unary_op!(SiluOp, TensorType);

// =======================================================================
// RsqrtOp (`mkg.rsqrt`)
// =======================================================================

/// Reciprocal square root `1 / sqrt(x)`, applied to each element.
///
/// ```text
/// v1 = mkg.rsqrt (v0) : mkg.tensor <[B], f32, gpu:0>
/// ```
#[pliron_op(
    name = "mkg.rsqrt",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [
        OneOpdInterface, OneResultInterface, SingleDeviceInterface,
        SameOperandsType, SameResultsType, SameOperandsAndResultType,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct RsqrtOp;

impl_no_side_effects!(RsqrtOp);
impl_same_type_unary_op!(RsqrtOp, TensorType);

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_type, parse_values};
    use pliron::{common_traits::Verify, context::Context, op::Op, operation::Operation};

    const TENSOR: &str = "mkg.tensor <[B, 4096], f16, gpu:0>";

    /// Builds the op directly, bypassing `new`, so it can be given bad types.
    fn verify_raw(operand: &str, result: &str) -> pliron::result::Result<()> {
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
        op.deref(ctx).verify(ctx)
    }

    /// The op's verifier is `succ`, so its interface list and operand types are the whole check,
    /// and nothing else guards them.
    #[test]
    fn interfaces_check_the_types() {
        verify_raw(TENSOR, TENSOR).expect("the same type twice is valid");
        let other = "mkg.tensor <[B, 4096], f32, gpu:0>";
        assert!(verify_raw(TENSOR, other).is_err(), "types differ");
        let int = "builtin.integer si64";
        assert!(verify_raw(int, int).is_err(), "not a tensor");
    }
}
