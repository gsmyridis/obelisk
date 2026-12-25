//! Elementwise ops on two fields, broadcasting by axis: `add` and `mul`.

use common::{TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};

use super::ElementwiseErr;
use crate::{interfaces::ElementwiseOpInterface, types::FieldType};

// =======================================================================
// Shared Constructor & Verifier
// =======================================================================

macro_rules! impl_binary_op {
    ($op:ident) => {
        impl $op {
            /// Creates the op. The result's axes are the union of the operands' axes.
            /// The new op is not inserted into any block.
            ///
            /// # Errors
            ///
            /// Returns an error if an operand is not a [`FieldType`] or the dtypes
            /// differ.
            pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Result<Self> {
                let (axes, l, r) = {
                    let l = FieldType::of_value(ctx, lhs)?;
                    let r = FieldType::of_value(ctx, rhs)?;
                    (l.axes().union(r.axes()), l.dtype(), r.dtype())
                };
                if l != r {
                    return input_err_noloc!(ElementwiseErr::DTypeMismatch { lhs: l, rhs: r });
                }
                let ty = FieldType::get(ctx, axes, l).into();
                let info = Self::get_concrete_op_info();
                let op = Operation::new(ctx, info, vec![ty], vec![lhs, rhs], vec![], 0);
                Ok(Self { op })
            }
        }

        impl Verify for $op {
            fn verify(&self, ctx: &Context) -> Result<()> {
                let res = FieldType::of_value(ctx, self.get_result_res(ctx))?.dtype();
                for opd in [self.get_operand_lhs(ctx), self.get_operand_rhs(ctx)] {
                    let dtype = FieldType::of_value(ctx, opd)?.dtype();
                    if dtype != res {
                        return verify_err!(
                            self.loc(ctx),
                            ElementwiseErr::DTypeMismatch {
                                lhs: dtype,
                                rhs: res
                            }
                        );
                    }
                }
                Ok(())
            }
        }
    };
}

// =======================================================================
// AddOp (`mkf.add`)
// =======================================================================

/// Elementwise sum, broadcasting by axis.
///
/// ```text
/// v2 = mkf.add (v0, v1) : mkf.field <{d0, d1}, bf16>
/// ```
#[pliron_op(
    name = "mkf.add",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: FieldType, rhs: FieldType),
    results = (res: FieldType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, ElementwiseOpInterface],
)]
#[derive(Debug)]
pub struct AddOp;

impl_no_side_effects!(AddOp);
impl_binary_op!(AddOp);

// =======================================================================
// MulOp (`mkf.mul`)
// =======================================================================

/// Elementwise product, broadcasting by axis.
///
/// ```text
/// // scale every row d0 of an accumulator by one number
/// v2 = mkf.mul (acc, inv_rms) : mkf.field <{d0, d1}, f32>
/// ```
#[pliron_op(
    name = "mkf.mul",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: FieldType, rhs: FieldType),
    results = (res: FieldType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, ElementwiseOpInterface],
)]
#[derive(Debug)]
pub struct MulOp;

impl_no_side_effects!(MulOp);
impl_binary_op!(MulOp);
