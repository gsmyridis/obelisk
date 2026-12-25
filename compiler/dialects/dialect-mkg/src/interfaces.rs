use pliron::{context::Context, op::Op, result::Result, verify_err, verify_err_noloc};
use pliron_derive::op_interface;
use thiserror::Error;

use common::Device;

use crate::types::TensorType;

/// All operands and results of the an operation have a device
/// must be on the same device.
#[op_interface]
pub trait SingleDeviceInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let operation = op.get_operation().deref(ctx);
        let mut expected: Option<Device> = None;

        let all_types = operation.operand_types(ctx).chain(operation.result_types());
        for ty in all_types {
            if let Some(tensor) = ty.deref(ctx).downcast_ref::<TensorType>() {
                match expected {
                    None => expected = Some(tensor.device()),
                    Some(device) if device != tensor.device() => {
                        return verify_err_noloc!(
                            "SingleDeviceInterface violation: expected device {}, found {}",
                            device,
                            tensor.device()
                        );
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

// =======================================================================
// StructuredOpInterface
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StructuredOpErr {
    #[error("operand {operand} is updated in place, so it must be an input of the graph")]
    UpdatesComputedValue { operand: usize },
    #[error(
        "operand {operand} is updated in place, so nothing else may use it, but it has {uses} uses"
    )]
    UpdatedValueIsShared { operand: usize, uses: usize },
}

/// How a structured op may be split along one dimension of its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridAxis {
    /// Independent rows: the schedule picks how many one Task computes.
    Rows,
    /// Every Task computes exactly this many consecutive elements.
    Fixed(i64),
    /// Not split: one Task computes the whole dimension.
    Whole,
}

/// Which part of one operand dimension a Task reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimRead {
    /// All of it, or a part that is only known at run time.
    Whole,
    /// The tile that the Task has along this grid axis.
    Axis(usize),
}

/// An op that no `mkf.kernel` can express, such as a lookup by a runtime index.
///
/// It passes through `mkf` unchanged and becomes one Task family. The interface says how the op
/// splits into Tasks and what each of them touches, which is all that scheduling, Event
/// analysis and bufferization need to know. It names no tile sizes and no hardware.
#[op_interface]
pub trait StructuredOpInterface {
    /// One entry per dimension of the op's only result, in order.
    fn grid_axes(&self, ctx: &Context) -> Vec<GridAxis>;

    /// One entry per dimension of operand `operand`.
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
        let Some(this) = pliron::op::op_cast::<dyn StructuredOpInterface>(op) else {
            return Ok(());
        };
        for operand in this.updated_operands() {
            let value = op.get_operation().deref(ctx).get_operand(operand);
            if value.defining_op().is_some() {
                return verify_err!(
                    op.loc(ctx),
                    StructuredOpErr::UpdatesComputedValue { operand }
                );
            }
            let uses = value.num_uses(ctx);
            if uses != 1 {
                return verify_err!(
                    op.loc(ctx),
                    StructuredOpErr::UpdatedValueIsShared { operand, uses }
                );
            }
        }
        Ok(())
    }
}
