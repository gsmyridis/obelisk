//! The rules that make a scheduled graph legal: S1 to S5 for each op, and constant trigger counts
//! for each gated edge.
//!
//! | Rule | Says | Without it |
//! | --- | --- | --- |
//! | S1 | Every axis is in `grid` or in `stream`, and in only one of them | Elements are skipped or computed twice |
//! | S2 | Every reduction axis is in `stream` | Several Tasks add to one output tile |
//! | S3 | Every grid axis is in every output | Several Tasks write the same output tile |
//! | S4 | Extents and tile sizes are positive, and a cluster divides its grid tile | Tile counts are undefined |
//! | S5 | `wait` and `reuse` name operands for which they have an effect, and retained operands have a static size | A clause is silently ignored, or SMEM use depends on a symbol |
//!
//! [`ScheduleAttr`] checks the parts of S1 and S4 that need no op. The checks
//! look at each op and each edge once and need no solver. `docs/Design.md` §7 is the
//! specification.

use common::{Dim, TypeExt};
use dialect_mkf::{
    axis::{AxisId, AxisSet},
    ops::kernel::KernelOp,
};
use dialect_mkg::{
    interfaces::{GridTile, StructuredOpInterface},
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use pliron::{
    common_traits::Verify,
    context::{Context, Ptr},
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    analysis::{
        events::{EventPlan, plan_events},
        footprint::{GatedEdge, reduced_axes, streams_over_producer_tiles},
        phases::{PhaseBody, derive_phases},
    },
    attributes::{ReusePolicy, ScheduleAttr, WaitGranularity, op_schedule},
};

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Violations of the schedule rules that [`verify_scheduled_graph`] finds.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleVerifyErr {
    #[error("op is missing its `schedule` attribute")]
    MissingSchedule,
    #[error("mkf.kernel header is malformed (cannot derive axis extents)")]
    MalformedKernel,
    #[error("op `{op_name}` inside mkg.graph is not a lowered mkf.kernel")]
    UnloweredOpInGraph { op_name: String },
    #[error("axis `{axis}` has non-positive static extent {extent}")]
    NonPositiveAxisExtent { axis: AxisId, extent: i64 },
    #[error("schedule references axis `{axis}` out of bounds for kernel with {num_axes} axes")]
    AxisOutOfBounds { axis: AxisId, num_axes: usize },
    #[error("kernel axis `{axis}` is missing from schedule `grid` and `stream`")]
    MissingAxis { axis: AxisId },
    #[error("reduction axis `{axis}` must be placed in `stream`, not `grid`")]
    ReductionAxisInGrid { axis: AxisId },
    #[error("grid axis `{axis}` is missing from yielded output {output_index}")]
    GridAxisMissingFromOutput { axis: AxisId, output_index: usize },
    #[error(
        "schedule `{clause}` references operand `in {operand_index}`, \
         out of bounds for kernel with {num_inputs} inputs"
    )]
    OperandIndexOutOfBounds {
        clause: &'static str,
        operand_index: usize,
        num_inputs: usize,
    },
    #[error(
        "schedule `reuse` on `in {operand_index}` requires operand to be consumed \
         in >= 2 stream passes, got {pass_count}"
    )]
    ReuseRequiresMultiPass {
        operand_index: usize,
        pass_count: usize,
    },
    #[error(
        "schedule `reuse = retain` on `in {operand_index}` requires static stream extents, \
         but axis `{axis}` has symbolic extent `{symbol}`"
    )]
    RetainRequiresStaticStreamAxis {
        operand_index: usize,
        axis: AxisId,
        symbol: String,
    },
    #[error("schedule `wait = stream_step` on `in {operand_index}` requires a gated operand")]
    StreamStepWaitOnUngatedOperand { operand_index: usize },
    #[error(
        "schedule `wait = stream_step` on `in {operand_index}` requires a consumer stream axis \
         matching a producer grid axis"
    )]
    StreamStepWaitWithoutMatchingProducerGrid { operand_index: usize },
    #[error(
        "schedule of a structured op must have one `grid` axis per result dimension, tiled the way \
         the op allows, and nothing else"
    )]
    IllegalStructuredSchedule,
}

// =======================================================================
// Whole Graph
// =======================================================================

/// Checks every schedule in `graph` and returns the Events that its gated edges need.
///
/// # Errors
///
/// Returns a [`ScheduleVerifyErr`] for a violation of S1 to S5, a
/// [`ScheduleAttrErr`](crate::ScheduleAttrErr) for a schedule that is illegal by itself, or an
/// [`EventPlanErr`](crate::EventPlanErr) for an edge without constant trigger counts.
pub fn verify_scheduled_graph(ctx: &Context, graph: GraphOp) -> Result<EventPlan> {
    let entry = graph.get_entry_block(ctx);

    for op in entry.iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            continue;
        }
        let op_dyn = Operation::get_op_dyn(op, ctx);
        if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            verify_kernel_schedule(ctx, kernel)?;
        } else if let Some(structured) = op_cast::<dyn StructuredOpInterface>(&*op_dyn) {
            verify_structured_schedule(ctx, op, &structured.grid_tiles(ctx))?;
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return verify_err!(
                op.deref(ctx).loc(),
                ScheduleVerifyErr::UnloweredOpInGraph { op_name }
            );
        }
    }
    // The rest of S5 compares the schedules of two ops, so it needs all of them to be legal.
    for op in entry.iter(ctx) {
        if Operation::is_op::<KernelOp>(op, ctx) {
            verify_stream_step_waits(ctx, op)?;
        }
    }

    plan_events(ctx, graph)
}

/// S5 for `wait = stream_step`: the operand is gated, and the consumer streams over a dimension
/// that the producer splits between Tasks.
fn verify_stream_step_waits(ctx: &Context, consumer: Ptr<Operation>) -> Result<()> {
    let loc = consumer.deref(ctx).loc().clone();
    let schedule = op_schedule(ctx, consumer).expect("verified before");
    for (&operand_index, &granularity) in schedule.wait_overrides() {
        if granularity != WaitGranularity::StreamStep {
            continue;
        }
        let Some(edge) = GatedEdge::into_operand(ctx, consumer, operand_index) else {
            return verify_err!(
                loc,
                ScheduleVerifyErr::StreamStepWaitOnUngatedOperand { operand_index }
            );
        };
        let producer_schedule = op_schedule(ctx, edge.producer).expect("verified before");
        if !streams_over_producer_tiles(ctx, edge, &producer_schedule, &schedule).unwrap_or(false) {
            return verify_err!(
                loc,
                ScheduleVerifyErr::StreamStepWaitWithoutMatchingProducerGrid { operand_index }
            );
        }
    }
    Ok(())
}

/// The schedule that `op` must have, checked by itself.
fn verified_schedule(ctx: &Context, op: Ptr<Operation>) -> Result<ScheduleAttr> {
    let schedule = op_schedule(ctx, op)
        .ok_or_else(|| verify_error!(op.deref(ctx).loc(), ScheduleVerifyErr::MissingSchedule))?;
    schedule.verify(ctx)?;
    Ok(schedule)
}

// =======================================================================
// Structured Ops
// =======================================================================

/// Checks that the grid has one axis per result dimension, tiled the way the op allows. The op has
/// no stream loop, so `stream`, `wait` and `reuse` would have no effect.
fn verify_structured_schedule(ctx: &Context, op: Ptr<Operation>, axes: &[GridTile]) -> Result<()> {
    let schedule = verified_schedule(ctx, op)?;
    let result = op.deref(ctx).get_result(0);
    let shape = TensorType::of_value(ctx, result)?.shape().to_vec();
    let mut dims = axes.iter().zip(&shape).zip(schedule.grid());
    let legal = schedule.stream().is_empty()
        && schedule.wait_overrides().is_empty()
        && schedule.reuse_policies().is_empty()
        && schedule.grid().len() == axes.len()
        && axes.len() == shape.len()
        && dims.all(|((axis, extent), at)| match (axis, extent) {
            (GridTile::Any, _) => true,
            (GridTile::Fixed(n), _) | (GridTile::Whole, Dim::Static(n)) => at.tile_size == *n,
            (GridTile::Whole, Dim::Symbolic(_)) => false,
        });
    if !legal {
        return verify_err!(
            op.deref(ctx).loc(),
            ScheduleVerifyErr::IllegalStructuredSchedule
        );
    }
    Ok(())
}

// =======================================================================
// Kernels
// =======================================================================

/// Checks S1 to S5 on one kernel, except for the part of S5 that concerns its producers.
fn verify_kernel_schedule(ctx: &Context, kernel: KernelOp) -> Result<()> {
    let schedule = verified_schedule(ctx, kernel.get_operation())?;
    let Some(axis_dims) = kernel.axis_dims(ctx) else {
        return verify_err!(kernel.loc(ctx), ScheduleVerifyErr::MalformedKernel);
    };
    verify_axes(ctx, kernel, &schedule, &axis_dims)?;
    verify_disjoint_writes(ctx, kernel, &schedule)?;
    verify_operand_clauses(ctx, kernel, &schedule, &axis_dims)
}

/// S1 and S4: `grid` and `stream` share out all axes of the kernel, whose extents are positive.
fn verify_axes(
    ctx: &Context,
    kernel: KernelOp,
    schedule: &ScheduleAttr,
    axis_dims: &[Dim],
) -> Result<()> {
    let num_axes = axis_dims.len();
    let scheduled = schedule.grid_tiles().union(schedule.stream_axes());
    if let Some(axis) = scheduled.iter().find(|axis| axis.index() >= num_axes) {
        return verify_err!(
            kernel.loc(ctx),
            ScheduleVerifyErr::AxisOutOfBounds { axis, num_axes }
        );
    }
    for (index, dim) in (0..).zip(axis_dims) {
        let axis = AxisId::new(index).expect("a verified kernel has few enough axes");
        if let Dim::Static(extent @ ..=0) = *dim {
            return verify_err!(
                kernel.loc(ctx),
                ScheduleVerifyErr::NonPositiveAxisExtent { axis, extent }
            );
        }
        if !scheduled.contains(axis) {
            return verify_err!(kernel.loc(ctx), ScheduleVerifyErr::MissingAxis { axis });
        }
    }
    Ok(())
}

/// S2 and S3: no two Tasks write the same element of an output.
fn verify_disjoint_writes(ctx: &Context, kernel: KernelOp, schedule: &ScheduleAttr) -> Result<()> {
    let grid = schedule.grid_tiles();
    for op in kernel.get_body_block(ctx).iter(ctx) {
        if let Some(axis) = reduced_axes(ctx, op).intersection(grid).iter().next() {
            return verify_err!(
                op.deref(ctx).loc(),
                ScheduleVerifyErr::ReductionAxisInGrid { axis }
            );
        }
    }

    let out_accesses = kernel
        .get_attr_out_accesses(ctx)
        .expect("the axis extents were derived from it");
    for (output_index, access) in out_accesses.accesses().iter().enumerate() {
        if let Some(axis) = grid.difference(access.axis_set()).iter().next() {
            return verify_err!(
                kernel.loc(ctx),
                ScheduleVerifyErr::GridAxisMissingFromOutput { axis, output_index }
            );
        }
    }
    Ok(())
}

/// S5: `wait` and `reuse` name existing operands, and `reuse` names operands that several passes
/// read. An operand kept in SMEM must have a static size.
fn verify_operand_clauses(
    ctx: &Context,
    kernel: KernelOp,
    schedule: &ScheduleAttr,
    axis_dims: &[Dim],
) -> Result<()> {
    let num_inputs = kernel.get_operation().deref(ctx).get_num_operands();
    let waits = schedule.wait_overrides().keys().map(|&i| ("wait", i));
    let reuses = schedule.reuse_policies().keys().map(|&i| ("reuse", i));
    for (clause, operand_index) in waits.chain(reuses) {
        if operand_index >= num_inputs {
            return verify_err!(
                kernel.loc(ctx),
                ScheduleVerifyErr::OperandIndexOutOfBounds {
                    clause,
                    operand_index,
                    num_inputs,
                }
            );
        }
    }

    if schedule.reuse_policies().is_empty() {
        return Ok(());
    }
    let phases = derive_phases(ctx, kernel, schedule);
    let in_accesses = kernel
        .get_attr_in_accesses(ctx)
        .expect("the axis extents were derived from it");
    for (&operand_index, &policy) in schedule.reuse_policies() {
        let pass_count = phases.pass_count(operand_index);
        if pass_count < 2 {
            return verify_err!(
                kernel.loc(ctx),
                ScheduleVerifyErr::ReuseRequiresMultiPass {
                    operand_index,
                    pass_count,
                }
            );
        }
        if policy != ReusePolicy::Retain {
            continue;
        }
        let mut retained = AxisSet::EMPTY;
        collect_retained_axes(&phases, operand_index, false, &mut retained);
        let operand_axes = in_accesses.accesses()[operand_index].axis_set();
        for axis in retained.intersection(operand_axes) {
            if let Dim::Symbolic(symbol) = &axis_dims[axis.index()] {
                return verify_err!(
                    kernel.loc(ctx),
                    ScheduleVerifyErr::RetainRequiresStaticStreamAxis {
                        operand_index,
                        axis,
                        symbol: symbol.to_string(),
                    }
                );
            }
        }
    }
    Ok(())
}

/// Adds to `retained` the stream axes along which all of `operand_index` stays in SMEM under
/// `reuse = retain`: each axis with several passes that load it, and every axis inside one.
fn collect_retained_axes(
    body: &PhaseBody,
    operand_index: usize,
    inside_retained: bool,
    retained: &mut AxisSet,
) {
    let PhaseBody::Stream(phases) = body else {
        return;
    };
    let retain = inside_retained || phases.passes_loading(operand_index) >= 2;
    if retain {
        retained.insert(phases.axis);
    }
    for child in phases.children() {
        collect_retained_axes(child, operand_index, retain, retained);
    }
}
