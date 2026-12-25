//! Bilinear tensor contraction (`mkf.contract`).

use common::{DType, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_err_noloc,
    op::Op,
    operation::Operation,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::attributes::AxisSetAttr;
use crate::axis::{AxisId, AxisSet};
use crate::interfaces::ReduceOpInterface;
use crate::types::FieldType;

// =======================================================================
// Errors
// =======================================================================

/// Errors returned when constructing or verifying an [`ContractOp`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ContractErr {
    #[error("mkf.contract operands must have matching dtypes: ({lhs}, {rhs})")]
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

/// First-class bilinear contraction inside an `mkf.kernel`:
/// `res[...] = sum_{reduce_axes} lhs[...] * rhs[...]`.
///
/// Keeping contractions first-class (rather than scalarizing into `mul` + `add`)
/// satisfies Criterion 1 (no raising): contractions survive fusion intact all the
/// way to `mkt` / `mkgen` WGMMA and `tcgen05` lowering.
///
/// ```text
/// v2 = mkf.contract (v0, v1) reduce {d2} : mkf.field <{d0, d1}, f32>
/// ```
///
/// Both operands must share one input [`DType`]; the result's [`DType`] is the
/// explicit **accumulation dtype** (e.g. `f16` operands accumulating into `f32`).
/// Narrowing back to `f16` is always an explicit [`CastOp`](crate::ops::elementwise::cast::CastOp)
/// so rounding order is fixed in the IR (Criterion 2).
///
/// Together with [`ReduceOpInterface`], the verifier checks that:
/// - there are two [`FieldType`] operands with matching [`DType`]s and one
///   [`FieldType`] result;
/// - `reduce_axes` is present and non-empty;
/// - every reduced axis appears in **both** operands (an axis in only one
///   operand is a unary reduction, not a bilinear contraction);
/// - the result's axis set equals `(axes(lhs) ∪ axes(rhs)) \ reduce_axes`.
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
    /// Creates `contract(lhs, rhs) reduce reduce_axes` accumulating in `accum_dtype`.
    ///
    /// Result axes are inferred as `(axes(lhs) ∪ axes(rhs)) \ reduce_axes`.
    /// The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a [`FieldType`], operand dtypes
    /// differ, `reduce_axes` is empty, or any reduced axis does not appear in
    /// both operands.
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        reduce_axes: AxisSet,
        accum_dtype: DType,
    ) -> pliron::result::Result<Self> {
        let res_axes = {
            let lhs_ty = FieldType::of_value(ctx, lhs)?;
            let rhs_ty = FieldType::of_value(ctx, rhs)?;

            if lhs_ty.dtype() != rhs_ty.dtype() {
                return input_err_noloc!(ContractErr::DTypeMismatch {
                    lhs: lhs_ty.dtype(),
                    rhs: rhs_ty.dtype(),
                });
            }

            if reduce_axes.is_empty() {
                return input_err_noloc!(ContractErr::EmptyReduceAxes);
            }

            let shared = lhs_ty.axes().intersection(rhs_ty.axes());
            if let Some(axis) = reduce_axes.difference(shared).iter().next() {
                return input_err_noloc!(ContractErr::UnsharedReduceAxis { axis });
            }

            lhs_ty.axes().union(rhs_ty.axes()).difference(reduce_axes)
        };

        let res_ty = FieldType::get(ctx, res_axes, accum_dtype);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![res_ty.into()],
            vec![lhs, rhs],
            vec![],
            0,
        );
        let contract = Self { op };
        contract.set_reduced_axes(ctx, AxisSetAttr::new(reduce_axes));
        Ok(contract)
    }
}

impl Verify for ContractOp {
    fn verify(&self, ctx: &Context) -> pliron::result::Result<()> {
        let loc = self.loc(ctx);
        let lhs_ty = FieldType::of_value(ctx, self.get_operand_lhs(ctx))
            .map_err(|e| verify_error!(loc.clone(), e))?;
        let rhs_ty = FieldType::of_value(ctx, self.get_operand_rhs(ctx))
            .map_err(|e| verify_error!(loc.clone(), e))?;

        if lhs_ty.dtype() != rhs_ty.dtype() {
            return verify_err!(
                loc,
                ContractErr::DTypeMismatch {
                    lhs: lhs_ty.dtype(),
                    rhs: rhs_ty.dtype(),
                }
            );
        }

        let Some(reduced) = self.reduced_axes(ctx) else {
            return verify_err!(loc, ContractErr::MissingReduceAxes);
        };

        let shared = lhs_ty.axes().intersection(rhs_ty.axes());
        let unshared = reduced.difference(shared);
        if let Some(axis) = unshared.iter().next() {
            return verify_err!(loc, ContractErr::UnsharedReduceAxis { axis });
        }

        Ok(())
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::test::{parse_type, parse_values};
    use pliron::{
        builtin::{ops::FuncOp, types::FunctionType},
        identifier::Identifier,
        parsable::parse_from_str,
        printable::Printable,
        result::ExpectOk,
        r#type::Typed,
    };
    use rstest::rstest;

    fn ax(i: u8) -> AxisId {
        AxisId::new(i).unwrap()
    }

    fn ax_set(ids: &[u8]) -> AxisSet {
        let axes: Vec<_> = ids.iter().copied().map(ax).collect();
        AxisSet::from_axes(&axes)
    }

    /// Builds a raw `mkf.contract` bypassing `ContractOp::new` so verifier rules
    /// can be tested directly.
    fn verify_raw(
        lhs: &str,
        rhs: &str,
        res: &str,
        reduce_axes: Option<AxisSet>,
    ) -> pliron::result::Result<()> {
        let ctx = &mut Context::new();
        let operands = parse_values(ctx, &[lhs, rhs]);
        let res_ty = parse_type(ctx, res);
        let op = Operation::new(
            ctx,
            ContractOp::get_concrete_op_info(),
            vec![res_ty],
            operands,
            vec![],
            0,
        );
        if let Some(axes) = reduce_axes {
            let contract = Operation::get_op::<ContractOp>(op, ctx).unwrap();
            contract.set_reduced_axes(ctx, AxisSetAttr::new(axes));
        }
        op.deref(ctx).verify(ctx)
    }

    #[rstest]
    #[case::matmul(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        &[2],
        DType::F32,
        "mkf.field <{d0, d1}, f32>",
    )]
    #[case::batched_shared_free_axis(
        "mkf.field <{d0, d1, d3}, f16>",
        "mkf.field <{d0, d3, d2}, f16>",
        &[3],
        DType::F32,
        "mkf.field <{d0, d1, d2}, f32>",
    )]
    #[case::dot_product_scalar_result(
        "mkf.field <{d0}, f16>",
        "mkf.field <{d0}, f16>",
        &[0],
        DType::F32,
        "mkf.field <{}, f32>",
    )]
    fn new_builds_contract_and_roundtrips(
        #[case] lhs: &str,
        #[case] rhs: &str,
        #[case] reduce: &[u8],
        #[case] accum: DType,
        #[case] expected_res: &str,
    ) {
        let ctx = &mut Context::new();
        let lhs_ty = parse_type(ctx, lhs);
        let rhs_ty = parse_type(ctx, rhs);
        let expected_ty = parse_type(ctx, expected_res);

        let func_ty = FunctionType::get(ctx, vec![lhs_ty, rhs_ty], vec![]);
        let func = FuncOp::new(ctx, Identifier::try_from("f").unwrap(), func_ty);
        let block = func.get_entry_block(ctx);
        let lhs_val = block.deref(ctx).get_argument(0);
        let rhs_val = block.deref(ctx).get_argument(1);

        let reduce_axes = ax_set(reduce);
        let contract = ContractOp::new(ctx, lhs_val, rhs_val, reduce_axes, accum).expect_ok(ctx);
        assert_eq!(contract.get_result_res(ctx).get_type(ctx), expected_ty);
        contract.get_operation().insert_at_back(block, ctx);
        contract
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .expect_ok(ctx);

        let printed = func.get_operation().disp(ctx).to_string();
        let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        let parsed_func = Operation::get_op::<FuncOp>(parsed, ctx).expect("a builtin.func");
        let body_ops: Vec<_> = parsed_func.get_entry_block(ctx).iter(ctx).collect();
        assert_eq!(body_ops.len(), 1);
        let parsed_contract =
            Operation::get_op::<ContractOp>(body_ops[0], ctx).expect("an mkf.contract");
        parsed_contract
            .get_operation()
            .deref(ctx)
            .verify(ctx)
            .expect_ok(ctx);
        assert_eq!(
            parsed_contract.get_result_res(ctx).get_type(ctx),
            expected_ty
        );
        assert_eq!(parsed_contract.reduced_axes(ctx), Some(reduce_axes));
    }

    #[rstest]
    #[case::dtype_mismatch(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, bf16>",
        &[2],
        ContractErr::DTypeMismatch { lhs: DType::F16, rhs: DType::BF16 },
    )]
    #[case::empty_reduce_axes(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        &[],
        ContractErr::EmptyReduceAxes,
    )]
    #[case::unshared_reduce_axis(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        &[0],
        ContractErr::UnsharedReduceAxis { axis: ax(0) },
    )]
    fn new_rejects_invalid_contract(
        #[case] lhs: &str,
        #[case] rhs: &str,
        #[case] reduce: &[u8],
        #[case] expected: ContractErr,
    ) {
        let ctx = &mut Context::new();
        let vals = parse_values(ctx, &[lhs, rhs]);
        let err = ContractOp::new(ctx, vals[0], vals[1], ax_set(reduce), DType::F32).unwrap_err();
        assert_eq!(err.err.downcast_ref::<ContractErr>(), Some(&expected));
    }

    #[test]
    fn new_rejects_non_field_operand() {
        let ctx = &mut Context::new();
        let vals = parse_values(ctx, &["builtin.integer si64", "mkf.field <{d0}, f16>"]);
        assert!(ContractOp::new(ctx, vals[0], vals[1], ax_set(&[0]), DType::F32).is_err());
    }

    #[rstest]
    #[case::dtype_mismatch(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, bf16>",
        "mkf.field <{d0, d1}, f32>",
        Some(ax_set(&[2])),
        Some(ContractErr::DTypeMismatch { lhs: DType::F16, rhs: DType::BF16 }),
    )]
    // d0 is in lhs but not rhs; ReduceOpInterface passes because res == {d1, d2},
    // so ContractOp::verify must reject it.
    #[case::unshared_reduce_axis(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        "mkf.field <{d1, d2}, f32>",
        Some(ax_set(&[0])),
        Some(ContractErr::UnsharedReduceAxis { axis: ax(0) }),
    )]
    // The remaining cases exercise ReduceOpInterface::verify.
    #[case::missing_reduce_axes(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        "mkf.field <{d0, d1}, f32>",
        None,
        None
    )]
    #[case::empty_reduce_axes(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        "mkf.field <{d0, d1, d2}, f32>",
        Some(AxisSet::EMPTY),
        None
    )]
    #[case::reduced_axis_absent_from_all_operands(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        "mkf.field <{d0, d1, d2}, f32>",
        Some(ax_set(&[3])),
        None,
    )]
    #[case::wrong_result_axes(
        "mkf.field <{d0, d2}, f16>",
        "mkf.field <{d2, d1}, f16>",
        "mkf.field <{d0}, f32>",
        Some(ax_set(&[2])),
        None,
    )]
    fn verify_rejects_invalid_contract(
        #[case] lhs: &str,
        #[case] rhs: &str,
        #[case] res: &str,
        #[case] reduce_axes: Option<AxisSet>,
        #[case] expected: Option<ContractErr>,
    ) {
        let err = verify_raw(lhs, rhs, res, reduce_axes).unwrap_err();
        if let Some(expected) = expected {
            assert_eq!(err.err.downcast_ref::<ContractErr>(), Some(&expected));
        }
    }
}
