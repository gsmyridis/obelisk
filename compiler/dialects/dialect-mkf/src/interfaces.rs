//! What a body op does to the kernel's axes: keep them all, or reduce some away.
//!
//! Fusion rules and schedule analyses ask through these interfaces instead of matching op
//! names, so a new activation function needs no change in them.

use common::{TypeExt, ir::single_result_type};
use pliron::{
    context::Context,
    derive::op_interface,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    verify_err, verify_error,
};

use crate::{attributes::AxisSetAttr, axis::AxisSet, types::FieldType};

// The key is also spelled in the `format` strings of `mkf.contract` and `mkf.reduce`.
pliron::dict_key!(ATTR_KEY_REDUCE_AXES, "reduce_axes");

/// An op where each result element depends only on the same position of its operands, such as
/// `mkf.relu`, `mkf.mul` or `mkf.const`.
///
/// An operand that lacks an axis of the result is repeated along it, so no op has to say that
/// it broadcasts.
///
/// The verifier checks that:
/// - the op has exactly one result, and all operands and the result are fields;
/// - the result's axes are the union of the operands' axes (none for a constant).
#[op_interface]
pub trait ElementwiseOpInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let operation = op.get_operation().deref(ctx);
        let result = single_result_type::<FieldType>(ctx, &operation)?;
        if result.axes() != operand_axes(ctx, &operation)? {
            return verify_err!(
                op.loc(ctx),
                "elementwise result axes must equal union of operand axes"
            );
        }
        Ok(())
    }
}

/// An op that combines elements over one or more axes, which its result no longer has:
/// `mkf.contract` and `mkf.reduce`.
///
/// The verifier checks that:
/// - the op has exactly one result, and all operands and the result are fields;
/// - it reduces at least one axis, and each reduced axis appears in some operand;
/// - the result's axes are the union of the operands' axes minus the reduced ones.
#[op_interface]
pub trait ReduceOpInterface {
    /// The axes that this op reduces, or `None` if the attribute is missing (the verifier
    /// rejects that).
    fn reduced_axes(&self, ctx: &Context) -> Option<AxisSet> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<AxisSetAttr>(&ATTR_KEY_REDUCE_AXES)
            .map(AxisSetAttr::axes)
    }

    /// Changes which axes this op reduces. The caller updates the result type.
    fn set_reduced_axes(&self, ctx: &Context, axes: AxisSet) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_REDUCE_AXES.clone(), AxisSetAttr::new(axes));
    }

    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let operation = op.get_operation().deref(ctx);
        let result = single_result_type::<FieldType>(ctx, &operation)?;
        let operand_axes = operand_axes(ctx, &operation)?;
        let Some(reduced) = op_cast::<dyn ReduceOpInterface>(op)
            .expect("op must implement ReduceOpInterface")
            .reduced_axes(ctx)
        else {
            return verify_err!(
                loc,
                "op does not have 'reduce_axes' attribute (AxisSetAttr)."
            );
        };

        if reduced.is_empty() {
            return verify_err!(loc, "reduction op must reduce at least one axis");
        }
        if !reduced.is_subset(operand_axes) {
            return verify_err!(
                loc,
                "reduction op reduces an axis not present in any operand"
            );
        }
        if result.axes() != operand_axes.difference(reduced) {
            return verify_err!(
                loc,
                "reduction result axes must equal operand axes minus reduced axes"
            );
        }
        Ok(())
    }
}

/// The union of the operands' axes, or a verifier error if an operand is not a field.
fn operand_axes(ctx: &Context, operation: &Operation) -> Result<AxisSet> {
    operation
        .operands()
        .try_fold(AxisSet::EMPTY, |axes, value| {
            let field = FieldType::of_value(ctx, value)
                .map_err(|e| verify_error!(operation.loc().clone(), e))?;
            Ok(axes.union(field.axes()))
        })
}
