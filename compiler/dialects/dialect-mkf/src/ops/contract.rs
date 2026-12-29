//! `mkf.contract`: sums of products, the op behind every matrix multiplication.

use common::{DType, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_error,
};
use thiserror::Error;

use crate::{
    attributes::AxisSetAttr,
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    types::FieldType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkf.contract`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ContractErr {
    #[error(
        "mkf.contract cannot multiply {lhs} by {rhs}: the dtypes must match, or the right one be packed"
    )]
    DTypeMismatch { lhs: DType, rhs: DType },
    #[error("mkf.contract is missing `reduce_axes` attribute")]
    MissingReduceAxes,
    #[error("mkf.contract must reduce at least one axis")]
    EmptyReduceAxes,
    #[error("reduced axis {axis} must appear in both operands of mkf.contract")]
    UnsharedReduceAxis { axis: AxisId },
}

// =======================================================================
// ContractOp (`mkf.contract`)
// =======================================================================

/// Sums the products of two fields over `reduce_axes`:
/// `res[..] = sum_{reduce_axes} lhs[..] * rhs[..]`.
///
/// ```text
/// v2 = mkf.contract (v0, v1) reduce {d2} : mkf.field <{d0, d1}, f32>
/// ```
///
/// It is one op rather than an `mkf.mul` and an `mkf.reduce`, because GPUs have an instruction
/// for the whole and no later pass should have to recognise it again (criterion 1 in
/// `CLAUDE.md`).
///
/// Both operands have one dtype, or the right one a packed dtype such as `mxfp4`. The result's dtype is the accumulation dtype, which may be
/// wider; storing a narrower result takes an [`CastOp`](crate::ops::CastOp).
///
/// Together with [`ReduceOpInterface`], the verifier checks that:
/// - the operands have one dtype, or the right one is packed ([`DType::multiplies`]);
/// - at least one axis is reduced, and each reduced axis appears in both operands. An axis of
///   only one operand could be summed before the product, which is an `mkf.reduce`;
/// - the result's axes are the union of the operands' axes minus the reduced ones.
#[pliron_op(
    name = "mkf.contract",
    format = "`(` $0 `, ` $1 `) reduce ` attr($reduce_axes, $AxisSetAttr) ` : ` type($0)",
    operands = (lhs: FieldType, rhs: FieldType),
    results = (res: FieldType),
    interfaces = [OneResultInterface, NOpdsInterface<2>, ReduceOpInterface],
)]
#[derive(Debug)]
pub struct ContractOp;

impl_no_side_effects!(ContractOp);

impl ContractOp {
    /// Creates a contraction that accumulates in `accum_dtype`. The new op is not inserted into
    /// any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand is not a field, or for operands and axes that the verifier
    /// would reject.
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        reduce_axes: AxisSet,
        accum_dtype: DType,
    ) -> Result<Self> {
        let l = *FieldType::of_value(ctx, lhs)?;
        let r = *FieldType::of_value(ctx, rhs)?;
        check_operands(l, r, reduce_axes).map_err(|e| input_error_noloc!(e))?;

        let res_axes = l.axes().union(r.axes()).difference(reduce_axes);
        let res_ty = FieldType::get(ctx, res_axes, accum_dtype);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![lhs, rhs], vec![], 0);
        let contract = Self { op };
        contract.set_reduced_axes(ctx, reduce_axes);
        Ok(contract)
    }
}

impl Verify for ContractOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let lhs = *FieldType::of_value(ctx, self.get_operand_lhs(ctx))?;
        let rhs = *FieldType::of_value(ctx, self.get_operand_rhs(ctx))?;
        self.reduced_axes(ctx)
            .ok_or(ContractErr::MissingReduceAxes)
            .and_then(|reduced| check_operands(lhs, rhs, reduced))
            .map_err(|e| verify_error!(self.loc(ctx), e))
    }
}

/// The rules on operands and reduced axes, for the constructor and the verifier.
fn check_operands(
    lhs: FieldType,
    rhs: FieldType,
    reduced: AxisSet,
) -> std::result::Result<(), ContractErr> {
    if !lhs.dtype().multiplies(rhs.dtype()) {
        return Err(ContractErr::DTypeMismatch {
            lhs: lhs.dtype(),
            rhs: rhs.dtype(),
        });
    }
    if reduced.is_empty() {
        return Err(ContractErr::EmptyReduceAxes);
    }
    let shared = lhs.axes().intersection(rhs.axes());
    match reduced.difference(shared).iter().next() {
        Some(axis) => Err(ContractErr::UnsharedReduceAxis { axis }),
        None => Ok(()),
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_type, parse_values};

    fn axes(ids: &[u8]) -> AxisSet {
        ids.iter()
            .map(|&i| AxisSet::singleton(AxisId::id(i)))
            .fold(AxisSet::EMPTY, AxisSet::union)
    }

    /// Verifies `contract(lhs, rhs) reduce reduced : result`, built without `ContractOp::new`,
    /// as if it came from text.
    fn verify(lhs: &str, rhs: &str, reduced: Option<&[u8]>, result: &str) -> Result<()> {
        let ctx = &mut Context::new();
        let operands = parse_values(ctx, &[lhs, rhs]);
        let results = vec![parse_type(ctx, result)];
        let info = ContractOp::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        if let Some(ids) = reduced {
            let contract = Operation::get_op::<ContractOp>(op, ctx).unwrap();
            contract.set_reduced_axes(ctx, axes(ids));
        }
        op.deref(ctx).verify(ctx)
    }

    const A: &str = "mkf.field <{d0, d2}, f16>";
    const B: &str = "mkf.field <{d2, d1}, f16>";
    const B_BF16: &str = "mkf.field <{d2, d1}, bf16>";
    const AB: &str = "mkf.field <{d0, d1}, f32>";

    /// Contractions of other shapes than a matmul must stay legal: a batch axis that both
    /// operands share, and a dot product, whose result has no axes.
    #[test]
    fn accepts_every_shape_of_contraction() {
        let (x, y) = (
            "mkf.field <{d0, d1, d3}, f16>",
            "mkf.field <{d0, d2, d3}, f16>",
        );
        let v = "mkf.field <{d0}, f16>";
        for (lhs, rhs, reduced, result) in [
            (A, B, [2], AB),
            (x, y, [3], "mkf.field <{d0, d1, d2}, f32>"),
            (v, v, [0], "mkf.field <{}, f32>"),
        ] {
            verify(lhs, rhs, Some(&reduced), result)
                .unwrap_or_else(|e| panic!("should accept ({lhs}, {rhs}): {}", e.err));
        }
    }

    /// Rules of the op itself. The interface accepts all of these: in the second case the
    /// result has exactly the axes it expects after reducing `d0`.
    #[test]
    fn verify_rejects_operands_that_do_not_multiply() {
        for (rhs, reduced, result, expected) in [
            (
                B_BF16,
                2,
                AB,
                ContractErr::DTypeMismatch {
                    lhs: DType::F16,
                    rhs: DType::BF16,
                },
            ),
            (
                B,
                0,
                "mkf.field <{d1, d2}, f32>",
                ContractErr::UnsharedReduceAxis {
                    axis: AxisId::id(0),
                },
            ),
        ] {
            let err = verify(A, rhs, Some(&[reduced]), result).unwrap_err();
            assert_eq!(err.err.downcast_ref::<ContractErr>(), Some(&expected));
        }
    }

    /// Rules of `ReduceOpInterface`, one case per branch. `mkf.contract` stands in for every op
    /// that implements it.
    #[test]
    fn verify_rejects_result_axes_that_do_not_follow_from_the_reduction() {
        let all = "mkf.field <{d0, d1, d2}, f32>";
        for (reduced, result, message) in [
            (None, AB, "does not have 'reduce_axes'"),
            (Some(&[][..]), all, "at least one axis"),
            (Some(&[3][..]), all, "not present in any operand"),
            (
                Some(&[2][..]),
                "mkf.field <{d0}, f32>",
                "minus reduced axes",
            ),
        ] {
            let err = verify(A, B, reduced, result).unwrap_err().err.to_string();
            assert!(err.contains(message), "expected `{message}`, got `{err}`");
        }
    }
}
