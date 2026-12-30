//! The verifier of `mkf.kernel`.
//!
//! It works from the outside in. The header (access maps against tensor types) determines the
//! size of each axis and the field that each tensor becomes. The body is then checked against
//! those: its arguments, its yield, and every op in between.

use common::{Dim, ir::is_defined_inside};
use dialect_mkg::types::TensorType;
use pliron::{
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{WalkResult, immutable::walk_op, walk_advance, walk_break},
    },
    op::Op,
    operation::Operation,
    result::{Error, Result},
    r#type::{TypeHandle, Typed},
    value::Value,
    verify_err, verify_error,
};

use super::{Boundary, KernelErr, KernelOp};
use crate::{
    access::{AccessEntry, AccessMap, field_axes},
    attributes::AccessesAttr,
    axis::AxisId,
    types::FieldType,
};

// =======================================================================
// Header
// =======================================================================

/// What the header of a valid kernel says about its body.
pub(super) struct Header {
    /// The size of each axis, `d0` first.
    pub(super) axis_dims: Vec<Dim>,
    /// The field that each operand becomes.
    inputs: Vec<FieldType>,
    /// The field that each result is stored from.
    outputs: Vec<FieldType>,
}

/// The size of each axis seen so far, by [`AxisId::index`].
type AxisSizes = [Option<Dim>; AxisId::MAX as usize];

impl KernelOp {
    /// Checks the access maps against the operand and result types.
    pub(super) fn check_header(&self, ctx: &Context) -> Result<Header> {
        let op = self.op.deref(ctx);
        let mut sizes: AxisSizes = std::array::from_fn(|_| None);
        let mut check = |side, accesses: Option<&AccessesAttr>, types: Vec<TypeHandle>| {
            accesses
                .ok_or(KernelErr::MissingAccesses { side })
                .and_then(|maps| check_side(ctx, side, maps.accesses(), &types, &mut sizes))
                .map_err(|e| verify_error!(op.loc().clone(), e))
        };
        let inputs = check(
            Boundary::Operand,
            self.get_attr_in_accesses(ctx).as_deref(),
            op.operand_types(ctx).collect(),
        )?;
        let outputs = check(
            Boundary::Result,
            self.get_attr_out_accesses(ctx).as_deref(),
            op.result_types().collect(),
        )?;
        let axis_dims = dense_sizes(sizes).map_err(|e| verify_error!(op.loc().clone(), e))?;
        Ok(Header {
            axis_dims,
            inputs,
            outputs,
        })
    }
}

/// Checks the tensors on one side of the kernel. Records in `sizes` the size of each axis, and
/// returns the field that each tensor corresponds to.
fn check_side(
    ctx: &Context,
    side: Boundary,
    maps: &[AccessMap],
    types: &[TypeHandle],
    sizes: &mut AxisSizes,
) -> std::result::Result<Vec<FieldType>, KernelErr> {
    if maps.len() != types.len() {
        return Err(KernelErr::AccessCountMismatch {
            side,
            accesses: maps.len(),
            tensors: types.len(),
        });
    }
    let mut dtypes = Vec::with_capacity(types.len());
    for (index, (ty, map)) in types.iter().zip(maps).enumerate() {
        let ty = ty.deref(ctx);
        let Some(tensor) = ty.downcast_ref::<TensorType>() else {
            return Err(KernelErr::NotATensor { side, index });
        };
        if map.rank() != tensor.rank() {
            return Err(KernelErr::AccessRankMismatch {
                side,
                index,
                access_rank: map.rank(),
                tensor_rank: tensor.rank(),
            });
        }
        for (dim_index, (&entry, dim)) in map.entries().iter().zip(tensor.shape()).enumerate() {
            match entry {
                AccessEntry::Axis(axis) => {
                    let expected = sizes[axis.index()].get_or_insert_with(|| dim.clone());
                    if dim != expected {
                        return Err(KernelErr::AxisSizeMismatch {
                            side,
                            index,
                            axis,
                            expected: expected.clone(),
                            got: dim.clone(),
                        });
                    }
                }
                AccessEntry::PinnedZero if *dim != Dim::ONE => {
                    return Err(KernelErr::PinnedZeroNotUnit {
                        side,
                        index,
                        dim_index,
                        got: dim.clone(),
                    });
                }
                AccessEntry::PinnedZero => {}
                AccessEntry::Gathered { operand } => {
                    if let Some(reason) = index_operand_error(ctx, side, maps, types, operand) {
                        return Err(KernelErr::IllegalIndexOperand {
                            side,
                            index,
                            dim_index,
                            operand,
                            reason,
                        });
                    }
                }
            }
        }
        dtypes.push(tensor.dtype());
    }
    let fields = dtypes.into_iter().enumerate().map(|(index, dtype)| {
        let axes = field_axes(maps, index);
        FieldType { axes, dtype }
    });
    Ok(fields.collect())
}

/// Why positions cannot be read from operand `operand`, if they cannot.
fn index_operand_error(
    ctx: &Context,
    side: Boundary,
    maps: &[AccessMap],
    types: &[TypeHandle],
    operand: usize,
) -> Option<&'static str> {
    if side == Boundary::Result {
        // Two Tasks could write the same element.
        return Some("but only an operand may be read at a position known at run time");
    }
    let (Some(map), Some(ty)) = (maps.get(operand), types.get(operand)) else {
        return Some("which does not exist");
    };
    let ty = ty.deref(ctx);
    let dtype = ty.downcast_ref::<TensorType>().map(TensorType::dtype);
    if !dtype.is_some_and(|dtype| dtype.is_index()) {
        Some("which is not a tensor of 32- or 64-bit integers")
    } else if map.index_operands().next().is_some() {
        Some("whose own positions are read from an operand")
    } else {
        None
    }
}

/// The sizes of `d0..dN`, or an error naming the first axis below the last used one that no
/// access map uses.
fn dense_sizes(sizes: AxisSizes) -> std::result::Result<Vec<Dim>, KernelErr> {
    let count = sizes.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
    (0u8..)
        .zip(sizes)
        .take(count)
        .map(|(i, size)| {
            size.ok_or(KernelErr::AxisGap {
                axis: AxisId::id(i),
            })
        })
        .collect()
}

// =======================================================================
// Body
// =======================================================================

impl Verify for KernelOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let header = self.check_header(ctx)?;

        let args: Vec<Value> = self.get_body_block(ctx).deref(ctx).arguments().collect();
        if !have_types(ctx, &args, &header.inputs) {
            return verify_err!(self.loc(ctx), KernelErr::BodyArgsMismatch);
        }

        let Some(yield_op) = self.yield_op(ctx) else {
            return verify_err!(self.loc(ctx), KernelErr::MissingYield);
        };
        let yielded: Vec<Value> = yield_op.get_operation().deref(ctx).operands().collect();
        if !have_types(ctx, &yielded, &header.outputs) {
            return verify_err!(yield_op.loc(ctx), KernelErr::YieldTypesMismatch);
        }

        let mut state = BodyCheck {
            kernel: self.op,
            num_axes: header.axis_dims.len(),
        };
        match walk_op(
            ctx,
            &mut state,
            &WALKCONFIG_PREORDER_FORWARD,
            self.op,
            check_body_op,
        ) {
            WalkResult::Break(err) => Err(err),
            WalkResult::Continue(_) => Ok(()),
        }
    }
}

fn have_types(ctx: &Context, values: &[Value], expected: &[FieldType]) -> bool {
    values.len() == expected.len()
        && values.iter().zip(expected).all(|(value, expected)| {
            value
                .get_type(ctx)
                .deref(ctx)
                .downcast_ref::<FieldType>()
                .is_some_and(|field| field == expected)
        })
}

/// State for walking a kernel body in the verifier.
struct BodyCheck {
    kernel: Ptr<Operation>,
    num_axes: usize,
}

/// Checks one op nested in the kernel: it uses only values defined inside, and its results are
/// fields over the kernel's axes.
///
/// `IsolatedFromAboveInterface` declares the first rule, but Pliron does not check it.
fn check_body_op(ctx: &Context, state: &mut BodyCheck, node: IRNode) -> WalkResult<Error> {
    let IRNode::Operation(op) = node else {
        return walk_advance();
    };
    if op == state.kernel {
        return walk_advance();
    }
    let op = op.deref(ctx);

    for value in op.operands() {
        if !is_defined_inside(ctx, value, state.kernel) {
            let value = value.unique_name(ctx).to_string();
            return walk_break(verify_error!(op.loc(), KernelErr::UsesOuterValue { value }));
        }
    }
    for ty in op.result_types() {
        let ty = ty.deref(ctx);
        let Some(field) = ty.downcast_ref::<FieldType>() else {
            return walk_break(verify_error!(op.loc(), KernelErr::NonFieldBodyResult));
        };
        let num_axes = state.num_axes;
        if let Some(axis) = field.axes().iter().find(|axis| axis.index() >= num_axes) {
            return walk_break(verify_error!(
                op.loc(),
                KernelErr::AxisOutOfBounds { axis, num_axes }
            ));
        }
    }
    walk_advance()
}
