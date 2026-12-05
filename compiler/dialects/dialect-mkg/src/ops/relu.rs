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

use crate::{interfaces::SingleDeviceInterface, types::TensorType};

/// Rectified linear unit, applied to each element: `relu(x) = max(x, 0)`.
///
/// The result has exactly the operand's type: the same shape, dtype and
/// device. Because the two always agree, the type is printed once:
///
/// ```text
/// v3 = mkg.relu (v2) [] : mkg.tensor <[B, 4096], f16, gpu:0>
/// ```
///
/// Any shape is accepted, including rank 0 and symbolic dimensions, and so is
/// any dtype.
///
/// The op has no hand-written verifier. Its interfaces check everything: one
/// tensor operand, one tensor result, and both of the same type.
#[pliron_op(
    name = "mkg.relu",
    format = "`(` $0 `) ` attr_dict ` : ` type($0)",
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

impl ReluOp {
    /// Creates `relu(value)`. The result takes the operand's type.
    ///
    /// The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` is not a tensor.
    pub fn new(ctx: &mut Context, value: Value) -> pliron::result::Result<Self> {
        let ty: TypedHandle<TensorType> = TypedHandle::from_handle(value.get_type(ctx), ctx)?;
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
    use common::parse::{parse_type, parse_values};
    use pliron::{common_traits::Verify, result::ExpectOk};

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

    #[test]
    fn new_reuses_operand_type() {
        let ctx = &mut Context::new();
        let v = parse_values(ctx, &[TENSOR]);
        let op = ReluOp::new(ctx, v[0]).expect_ok(ctx);

        assert_eq!(
            op.get_result_res(ctx).get_type(ctx),
            parse_type(ctx, TENSOR)
        );
        // Anything `new` builds must also pass the verifier.
        op.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    }

    #[test]
    fn new_rejects_non_tensor_operand() {
        let ctx = &mut Context::new();
        let v = parse_values(ctx, &["builtin.integer si64"]);
        assert!(ReluOp::new(ctx, v[0]).is_err());
    }

    // The op's verifier is `succ`, so the next two tests are the only guard
    // on its interface list and operand spec.

    #[test]
    fn verify_rejects_result_type_differing_from_operand() {
        assert!(verify_raw(TENSOR, "mkg.tensor <[B, 4096], f32, gpu:0>").is_err());
    }

    /// Operand and result agree with each other, but neither is a tensor.
    #[test]
    fn verify_rejects_non_tensor_operand() {
        assert!(verify_raw("builtin.integer si64", "builtin.integer si64").is_err());
    }
}
