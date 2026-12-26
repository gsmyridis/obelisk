//! Elementwise ops on two tensors of the same type: `add` and `mul`.

use common::{TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{
        NOpdsInterface, OneResultInterface, SameOperandsAndResultType, SameOperandsType,
        SameResultsType,
    },
    context::Context,
    derive::pliron_op,
    input_err_noloc,
    op::Op,
    operation::Operation,
    printable::Printable,
    r#type::Typed,
    value::Value,
};

use super::ElementwiseErr;
use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Shared Constructor
// =======================================================================

macro_rules! same_type_binary {
    ($op:ident) => {
        impl $op {
            /// Creates the op. The result takes the operands' type. The new op is not
            /// inserted into any block.
            ///
            /// # Errors
            ///
            /// Returns an error if the operands are not tensors of one type.
            pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> pliron::result::Result<Self> {
                TensorType::of_value(ctx, lhs)?;
                TensorType::of_value(ctx, rhs)?;
                let ty = lhs.get_type(ctx);
                if ty != rhs.get_type(ctx) {
                    return input_err_noloc!(ElementwiseErr::OperandTypesDiffer {
                        lhs: ty.disp(ctx).to_string(),
                        rhs: rhs.get_type(ctx).disp(ctx).to_string(),
                    });
                }
                let info = Self::get_concrete_op_info();
                let op = Operation::new(ctx, info, vec![ty], vec![lhs, rhs], vec![], 0);
                Ok(Self { op })
            }
        }
    };
}

// =======================================================================
// AddOp (`mkg.add`)
// =======================================================================

/// Elementwise sum of two tensors of the same type.
///
/// ```text
/// v2 = mkg.add (v0, v1) : mkg.tensor <[B, 2048], bf16, gpu:0>
/// ```
#[pliron_op(
    name = "mkg.add",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: TensorType, rhs: TensorType),
    results = (res: TensorType),
    interfaces = [
        NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface,
        SameOperandsType, SameResultsType, SameOperandsAndResultType,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct AddOp;

impl_no_side_effects!(AddOp);
same_type_binary!(AddOp);

// =======================================================================
// MulOp (`mkg.mul`)
// =======================================================================

/// Elementwise product of two tensors of the same type.
///
/// ```text
/// v2 = mkg.mul (v0, v1) : mkg.tensor <[B, 2048], bf16, gpu:0>
/// ```
#[pliron_op(
    name = "mkg.mul",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: TensorType, rhs: TensorType),
    results = (res: TensorType),
    interfaces = [
        NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface,
        SameOperandsType, SameResultsType, SameOperandsAndResultType,
    ],
    verifier = "succ"
)]
#[derive(Debug)]
pub struct MulOp;

impl_no_side_effects!(MulOp);
same_type_binary!(MulOp);
