//! Lowering of the elementwise `mkg` ops.

use common::{DType, TypeExt};
use dialect_mkg::{
    ops::{
        AddOp as MkgAddOp, CastOp as MkgCastOp, MulOp as MkgMulOp, ReluOp as MkgReluOp,
        RsqrtOp as MkgRsqrtOp, SiluOp as MkgSiluOp,
    },
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
};

use super::{
    LowerErr, first_axes,
    views::{ViewSource, resolve_views},
};
use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    axis::AxisSet,
    ops::{AddOp, CastOp, ConstOp, KernelOp, MulOp, ReluOp, RsqrtOp, SiluOp},
    passes::index_or_push,
};

/// Which elementwise op an `mkg` op is. `mkf` has one of the same name for each.
#[derive(Debug, Clone, Copy)]
pub(super) enum ElementwiseKind {
    Relu,
    Silu,
    Rsqrt,
    Add,
    Mul,
    /// A cast to the given dtype.
    Cast(DType),
}

impl ElementwiseKind {
    /// The kind of `op`, or `None` if it is not elementwise.
    pub(super) fn of(ctx: &Context, op: Ptr<Operation>) -> Result<Option<Self>> {
        if let Some(cast) = Operation::get_op::<MkgCastOp>(op, ctx) {
            let dtype = TensorType::of_value(ctx, cast.get_result_res(ctx))?.dtype();
            return Ok(Some(Self::Cast(dtype)));
        }
        Ok(if Operation::is_op::<MkgReluOp>(op, ctx) {
            Some(Self::Relu)
        } else if Operation::is_op::<MkgSiluOp>(op, ctx) {
            Some(Self::Silu)
        } else if Operation::is_op::<MkgRsqrtOp>(op, ctx) {
            Some(Self::Rsqrt)
        } else if Operation::is_op::<MkgAddOp>(op, ctx) {
            Some(Self::Add)
        } else if Operation::is_op::<MkgMulOp>(op, ctx) {
            Some(Self::Mul)
        } else {
            None
        })
    }

    /// Creates the `mkf` op of this kind on `args`.
    fn build(self, ctx: &mut Context, args: &[Value]) -> Result<Ptr<Operation>> {
        Ok(match (self, args) {
            (Self::Relu, &[x]) => ReluOp::new(ctx, x)?.get_operation(),
            (Self::Silu, &[x]) => SiluOp::new(ctx, x)?.get_operation(),
            (Self::Rsqrt, &[x]) => RsqrtOp::new(ctx, x)?.get_operation(),
            (Self::Cast(dtype), &[x]) => CastOp::new(ctx, x, dtype)?.get_operation(),
            (Self::Add, &[x, y]) => AddOp::new(ctx, x, y)?.get_operation(),
            (Self::Mul, &[x, y]) => MulOp::new(ctx, x, y)?.get_operation(),
            _ => unreachable!("the mkg op has a verified operand count"),
        })
    }
}

/// An operand of the body op, once its views are folded.
enum BodyOperand {
    /// The body argument of the kernel input with this index.
    Input(usize),
    /// A constant, which the body creates itself.
    Const(f64, DType),
}

/// Lowers an elementwise op to a kernel with one axis per result dimension. Operands that are
/// read the same way, as in `mul (x, x)`, become one kernel input.
pub(super) fn lower_elementwise(
    ctx: &mut Context,
    op: Ptr<Operation>,
    kind: ElementwiseKind,
) -> Result<KernelOp> {
    let res = op.deref(ctx).get_result(0);
    let res_ty = res.get_type(ctx);
    let axes = first_axes(TensorType::of_value(ctx, res)?.rank())?;
    let entries: Vec<_> = axes.iter().copied().map(AccessEntry::Axis).collect();

    let mut inputs: Vec<(Value, AccessMap)> = Vec::new();
    let mut body_operands = Vec::new();
    for value in op.deref(ctx).operands() {
        body_operands.push(match resolve_views(ctx, value, entries.clone())? {
            ViewSource::Tensor(value, map) => {
                BodyOperand::Input(index_or_push(&mut inputs, (value, map)))
            }
            ViewSource::Const(value, dtype) => BodyOperand::Const(value, dtype),
        });
    }

    // A field has an axis only if some input has it, so a dimension along which every operand is
    // repeated would be missing from the result.
    let covered = inputs
        .iter()
        .fold(AxisSet::EMPTY, |axes, (_, map)| axes.union(map.axis_set()));
    if let Some(dim) = axes.iter().position(|&axis| !covered.contains(axis)) {
        let op_name = Operation::get_opid(op, ctx).to_string();
        return input_err_noloc!(LowerErr::BroadcastResult { op_name, dim });
    }

    let (values, maps) = inputs.into_iter().unzip();
    let kernel = KernelOp::new(
        ctx,
        values,
        vec![res_ty],
        AccessesAttr::new(maps),
        AccessesAttr::new(vec![AccessMap::new(entries)?]),
    )?;
    let body = kernel.get_body_block(ctx);
    let mut args = Vec::with_capacity(body_operands.len());
    for operand in body_operands {
        args.push(match operand {
            BodyOperand::Input(index) => body.deref(ctx).get_argument(index),
            BodyOperand::Const(value, dtype) => {
                let constant = ConstOp::new(ctx, value, dtype);
                constant.get_operation().insert_at_back(body, ctx);
                constant.get_result_res(ctx)
            }
        });
    }
    let body_op = kind.build(ctx, &args)?;
    body_op.insert_at_back(body, ctx);
    let result = body_op.deref(ctx).get_result(0);
    kernel.set_yield(ctx, vec![result])?;
    Ok(kernel)
}
