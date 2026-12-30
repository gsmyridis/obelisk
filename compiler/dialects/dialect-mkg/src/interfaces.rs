//! What passes and verifiers ask of an op without knowing which op it is.
//!
//! - [`SingleDeviceInterface`]: all tensors of the op live on one device.
//! - [`ProductOpInterface`]: the op is a sum of products, linear in both operands.
//! - [`StructuredOpInterface`]: how an op that is not an `mkf.kernel` splits into Tasks.

use common::{DType, Device};
use pliron::{
    context::{Context, Ptr},
    derive::op_interface,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_err_noloc,
};
use thiserror::Error;

use crate::types::TensorType;

// =======================================================================
// SingleDeviceInterface
// =======================================================================

/// An op whose operands and results all live on one device.
///
/// The interface has no methods. Listing it on an op is what makes the verifier check the rule.
/// Values that are not `mkg.tensor`s have no device and are skipped.
#[op_interface]
pub trait SingleDeviceInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let operation = op.get_operation().deref(ctx);
        let mut expected: Option<Device> = None;
        for ty in operation.operand_types(ctx).chain(operation.result_types()) {
            let ty = ty.deref(ctx);
            let Some(tensor) = ty.downcast_ref::<TensorType>() else {
                continue;
            };
            let found = tensor.device();
            let expected = *expected.get_or_insert(found);
            if found != expected {
                return verify_err_noloc!(
                    "SingleDeviceInterface violation: expected device {expected}, found {found}"
                );
            }
        }
        Ok(())
    }
}

// =======================================================================
// ProductOpInterface
// =======================================================================

/// A sum of products of operand 0, `x`, and operand 1, `w`, over the dimension `K`, which is the
/// last one of `x` and the second to last of `w`, or its only one.
///
/// The op is linear in both operands. This is what the algebraic rewrites need to know to move
/// factors past it or between its operands.
#[op_interface]
pub trait ProductOpInterface {
    /// Creates the same product of other operands, with a result of this dtype. The new op is not
    /// inserted into any block.
    fn with_operands(
        &self,
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        dtype: DType,
    ) -> Result<Ptr<Operation>>;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

// =======================================================================
// StructuredOpInterface
// =======================================================================

/// Errors from an op that updates an operand in place where the change could be observed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InPlaceUpdateErr {
    #[error("operand {operand} is updated in place, so it must be an input of the graph")]
    ComputedValue { operand: usize },
    #[error(
        "operand {operand} is updated in place, so nothing else may use it, but it has {uses} uses"
    )]
    SharedValue { operand: usize, uses: usize },
    #[error("operand {operand} is updated in place, but there are only {found} operands")]
    MissingOperand { operand: usize, found: usize },
}

/// How much of one result dimension a Task of a structured op may compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridTile {
    /// Any number of elements, because they are independent. The schedule picks it.
    Any,
    /// Exactly this many consecutive elements.
    Fixed(i64),
    /// All of them: the dimension is not split.
    Whole,
}

/// Which part of one operand dimension a Task reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimRead {
    /// All of it, or a part that is only known at run time.
    Whole,
    /// The tile that the Task has along this grid axis, which is also the number of a result
    /// dimension.
    Axis(usize),
}

/// An op that no `mkf.kernel` can express, such as a lookup by a runtime index.
///
/// It passes through `mkf` unchanged and becomes one Task family, with one grid axis per
/// dimension of its result. If it has several results, they have one shape, and a Task writes the
/// same tile of each. The interface says how the op splits into Tasks and what each
/// of them touches, which is all that scheduling, Event analysis and bufferization need to know.
/// It names no tile sizes that depend on hardware.
///
/// For `mkg.argmax`, `[B, V] -> [B]`: `grid_tiles` is `[Any]`, because the rows are independent,
/// and `operand_reads(0)` is `[Axis(0), Whole]`, because a Task reads its own rows entirely.
#[op_interface]
pub trait StructuredOpInterface {
    /// One entry per dimension of the result, in order.
    fn grid_tiles(&self, ctx: &Context) -> Vec<GridTile>;

    /// One entry per dimension of operand `operand`, in order.
    fn operand_reads(&self, ctx: &Context, operand: usize) -> Vec<DimRead>;

    /// Operands whose buffer the op also writes.
    ///
    /// Values are immutable, so this is only sound if nobody can tell: the operand must be an
    /// input of the graph that has no other use. The caller sees the new contents after a run.
    fn updated_operands(&self) -> Vec<usize> {
        vec![]
    }

    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let Some(this) = op_cast::<dyn StructuredOpInterface>(op) else {
            return Ok(());
        };
        for operand in this.updated_operands() {
            verify_updated_in_place(op, operand, ctx)?;
        }
        Ok(())
    }
}

/// Checks that nobody can tell that `op` overwrites its operand `operand`: it is an input of the
/// graph that nothing else uses.
pub(crate) fn verify_updated_in_place(op: &dyn Op, operand: usize, ctx: &Context) -> Result<()> {
    // Pliron runs the verifiers of an op's interfaces before the op's own, which is the one that
    // checks the number of operands.
    let found = op.get_operation().deref(ctx).get_num_operands();
    if operand >= found {
        return verify_err!(
            op.loc(ctx),
            InPlaceUpdateErr::MissingOperand { operand, found }
        );
    }
    let value = op.get_operation().deref(ctx).get_operand(operand);
    if value.defining_op().is_some() {
        return verify_err!(op.loc(ctx), InPlaceUpdateErr::ComputedValue { operand });
    }
    let uses = value.num_uses(ctx);
    if uses != 1 {
        return verify_err!(op.loc(ctx), InPlaceUpdateErr::SharedValue { operand, uses });
    }
    Ok(())
}
