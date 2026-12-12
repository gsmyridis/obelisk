//! MKF dialect operation interfaces.
//!
//! Fusion rules and downstream schedule/phase analyses inspect these interfaces
//! rather than matching concrete op names ("structure, not identity").

use common::{TypeExt, verify::get_single_result};
use pliron::{
    context::Context,
    derive::op_interface,
    location::Location,
    op::{Op, op_cast},
    operation::Operation,
    verify_err, verify_error,
};

use crate::attributes::AxisSetAttr;
use crate::axis::AxisSet;
use crate::types::FieldType;

pliron::dict_key!(ATTR_KEY_REDUCE_AXES, "reduce_axes");

/// Marker and verifier interface for elementwise ops inside an `mkf.kernel`
/// (e.g. `mkf.relu`, `mkf.cast`, `mkf.add`, `mkf.mul`, `mkf.const`).
///
/// An elementwise op computes each coordinate of its result solely from the
/// same coordinate of its operands, broadcasting automatically by [`AxisId`](crate::axis::AxisId).
///
/// The verifier checks that:
/// - the op has exactly one [`FieldType`] result;
/// - every operand (zero or more) is a [`FieldType`];
/// - the result's axis set equals the union of all operand axis sets (empty
///   for 0-ary scalar constants).
#[op_interface]
pub trait ElementwiseOpInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> pliron::result::Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let operation = op.get_operation().deref(ctx);

        let result = get_single_result::<FieldType>(&operation, ctx, &loc)?;
        let expected_axes = operand_axes_union(&operation, ctx, &loc)?;

        if result.axes() != expected_axes {
            return verify_err!(
                loc,
                "elementwise result axes must equal union of operand axes"
            );
        }

        Ok(())
    }
}

/// Interface for ops inside an `mkf.kernel` that eliminate one or more kernel
/// axes (e.g. `mkf.contract`, `mkf.reduce`).
///
/// The verifier checks that:
/// - the op has exactly one [`FieldType`] result and all operands are [`FieldType`]s;
/// - [`reduced_axes`](Self::reduced_axes) is non-empty;
/// - every reduced axis appears in at least one operand;
/// - the result's axis set equals the union of operand axis sets minus the
///   reduced axes.
#[op_interface]
pub trait ReduceOpInterface {
    /// Returns the set of kernel axes eliminated by this reduction.
    fn reduced_axes(&self, ctx: &Context) -> Option<AxisSet> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<AxisSetAttr>(&ATTR_KEY_REDUCE_AXES)
            .map(AxisSetAttr::axes)
    }

    /// Sets the `reduce_axes` attribute on this reduction op.
    fn set_reduced_axes(&self, ctx: &Context, axes: AxisSetAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_REDUCE_AXES.clone(), axes);
    }

    fn verify(op: &dyn Op, ctx: &Context) -> pliron::result::Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let operation = op.get_operation().deref(ctx);

        let result = get_single_result::<FieldType>(&operation, ctx, &loc)?;
        let operand_axes = operand_axes_union(&operation, ctx, &loc)?;
        let reduced = op_cast::<dyn ReduceOpInterface>(op)
            .expect("op must implement ReduceOpInterface")
            .reduced_axes(ctx)
            .ok_or(verify_error!(
                loc.clone(),
                "op does not have 'reduce_axes' attribute (AxisSetAttr)."
            ))?;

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

/// Returns the union of axis sets across all operands, verifying that every
/// operand is a [`FieldType`].
fn operand_axes_union(
    operation: &Operation,
    ctx: &Context,
    loc: &Location,
) -> pliron::result::Result<AxisSet> {
    let mut axes = AxisSet::EMPTY;
    for opd in operation.operands() {
        let field = FieldType::of_value(ctx, opd).map_err(|e| verify_error!(loc.clone(), e))?;
        axes = axes.union(field.axes());
    }
    Ok(axes)
}
