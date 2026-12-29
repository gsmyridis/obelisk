//! Views: ops that only say how to read another value, and compute nothing.
//!
//! `mkg.broadcast`, `mkg.transpose`, `mkg.take` and `mkg.const` get no kernel of their own. An
//! elementwise kernel reads through all of them, a product through all but constants, and a
//! reduction through transposes. A kernel that reads through a view reads the value behind it
//! instead, with a different access map:
//!
//! ```text
//! b = mkg.broadcast (v) dims [1] : ([64]) -> ([B, 64])
//! y = mkg.mul (x, b)     ->     y = mkf.kernel (x, v) [in [[d0, d1], [d1]], out [[d0, d1]]]
//!
//! b = mkg.take (v, ids) : ([32, 64], [B]) -> ([B, 64])
//! y = mkg.mul (x, b)     ->     y = mkf.kernel (x, ids, v) [in [[d0, d1], [d0], [in1, d1]], ...]
//! ```

use common::{DType, Dim, TypeExt};
use dialect_mkg::{
    ops::{BroadcastOp, ConstOp, TakeOp, TransposeOp},
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
};

use super::{first_axes, unsupported};
use crate::{
    access::{AccessEntry, AccessMap},
    attributes::AccessesAttr,
    ops::KernelOp,
    passes::index_or_push,
};

/// Whether `op` only says how to read another value.
pub(super) fn is_view(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<BroadcastOp>(op, ctx)
        || Operation::is_op::<ConstOp>(op, ctx)
        || Operation::is_op::<TransposeOp>(op, ctx)
        || Operation::is_op::<TakeOp>(op, ctx)
}

/// What stands behind a chain of views.
pub(super) enum ViewSource {
    /// A tensor, and the access map to read it with.
    Tensor(Value, AccessMap),
    /// A constant. It has no dimensions, so there is nothing to index.
    Const(f64, DType),
}

/// Follows `value` back through transposes to the tensor behind them. `entries[i]` is what indexes
/// dimension `i` of `value`. Returns that tensor, and what indexes its dimensions.
pub(super) fn resolve_transposes(
    ctx: &Context,
    mut value: Value,
    mut entries: Vec<AccessEntry>,
) -> (Value, Vec<AccessEntry>) {
    while let Some(op) = value.defining_op()
        && let Some(transpose) = Operation::get_op::<TransposeOp>(op, ctx)
    {
        entries = entries_before_transpose(&transpose.perm(ctx), &entries);
        value = transpose.get_operand_input(ctx);
    }
    (value, entries)
}

/// Follows `value` back through views to its source. `entries[i]` is what indexes dimension `i`
/// of `value`; each view on the way turns them into the entries of its own operand.
///
/// `inputs` are those that the new kernel has so far. The indices of an `mkg.take` are added to them.
pub(super) fn resolve_views(
    ctx: &Context,
    mut value: Value,
    mut entries: Vec<AccessEntry>,
    inputs: &mut Vec<(Value, AccessMap)>,
) -> Result<ViewSource> {
    loop {
        (value, entries) = resolve_transposes(ctx, value, entries);
        let Some(op) = value.defining_op() else {
            break;
        };
        if let Some(constant) = Operation::get_op::<ConstOp>(op, ctx) {
            let dtype = TensorType::of_value(ctx, value)?.dtype();
            return Ok(ViewSource::Const(constant.value(ctx), dtype));
        } else if let Some(broadcast) = Operation::get_op::<BroadcastOp>(op, ctx) {
            let input = broadcast.get_operand_input(ctx);
            let from = TensorType::of_value(ctx, input)?;
            let to = TensorType::of_value(ctx, value)?;
            entries = broadcast
                .dims(ctx)
                .iter()
                .zip(from.shape())
                .map(|(&d, size)| broadcast_entry(size, &to.shape()[d], entries[d]))
                .collect();
            value = input;
        } else if let Some(take) = Operation::get_op::<TakeOp>(op, ctx) {
            let indices = take.get_operand_indices(ctx);
            let rank = TensorType::of_value(ctx, indices)?.rank();
            let slice = entries.split_off(rank);
            let operand = match resolve_views(ctx, indices, entries, inputs)? {
                ViewSource::Tensor(indices, map) => index_or_push(inputs, (indices, map)),
                ViewSource::Const(..) => return unsupported(ctx, op),
            };
            entries = [&[AccessEntry::Gathered { operand }], &slice[..]].concat();
            value = take.get_operand_input(ctx);
        } else {
            break;
        }
    }
    Ok(ViewSource::Tensor(value, AccessMap::new(entries)?))
}

/// What indexes a dimension of size `from` that broadcasts to a dimension of size `to`, which
/// `entry` indexes. A size-1 dimension that is repeated is always read at position 0.
pub(super) fn broadcast_entry(from: &Dim, to: &Dim, entry: AccessEntry) -> AccessEntry {
    if *from == Dim::ONE && *to != Dim::ONE {
        AccessEntry::PinnedZero
    } else {
        entry
    }
}

/// The entries for the operand of a transpose, given those for its result. Dimension `i` of the
/// result is dimension `perm[i]` of the operand.
fn entries_before_transpose(perm: &[usize], entries: &[AccessEntry]) -> Vec<AccessEntry> {
    let mut before = vec![AccessEntry::PinnedZero; perm.len()];
    for (&operand_dim, &entry) in perm.iter().zip(entries) {
        before[operand_dim] = entry;
    }
    before
}

/// Lowers a transpose that is still read, by an op without a kernel or by the caller of the graph,
/// to a kernel that only copies. Its body yields
/// its argument, and the two access maps differ by the permutation.
pub(super) fn lower_transpose(ctx: &mut Context, transpose: TransposeOp) -> Result<KernelOp> {
    let input = transpose.get_operand_input(ctx);
    let res_ty = transpose.get_result_res(ctx).get_type(ctx);
    let perm = transpose.perm(ctx);
    let written: Vec<_> = first_axes(perm.len())?
        .into_iter()
        .map(AccessEntry::Axis)
        .collect();
    let read = entries_before_transpose(&perm, &written);

    let kernel = KernelOp::new(
        ctx,
        vec![input],
        vec![res_ty],
        AccessesAttr::new(vec![AccessMap::new(read)?]),
        AccessesAttr::new(vec![AccessMap::new(written)?]),
    )?;
    let arg = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
    kernel.set_yield(ctx, vec![arg])?;
    Ok(kernel)
}
