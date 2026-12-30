//! Footprints: which part of each tensor dimension one Task reads or writes.
//!
//! An access map uses each axis at most once, so a footprint is an axis-aligned box. It is
//! enough to describe each tensor dimension by itself, which [`DimAccessPattern`] does. Kernels
//! and structured ops answer the same two questions here, so Event planning does not need to know
//! which of the two it looks at.

use common::ir::find_producer_in_block;
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::AxisSet,
    interfaces::ReduceOpInterface,
    ops::kernel::KernelOp,
};
use dialect_mkg::interfaces::{DimRead, StructuredOpInterface};
use pliron::{
    context::{Context, Ptr},
    op::{op_cast, op_impls},
    operation::Operation,
};

use crate::attributes::{AxisPlacement, ScheduleAttr, WaitGranularity};

// =======================================================================
// Scheduled Ops
// =======================================================================

/// Whether `op` becomes a grid of Tasks: an `mkf.kernel` or a structured op.
pub fn is_schedulable_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<KernelOp>(op, ctx)
        || op_impls::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// The axes that index the operands which `kernel` reads positions from. Each combination of them
/// has a position of its own.
pub fn position_axes(ctx: &Context, kernel: KernelOp) -> AxisSet {
    let maps = kernel.in_maps(ctx);
    let index_operands = maps.iter().flat_map(AccessMap::index_operands);
    index_operands.fold(AxisSet::EMPTY, |axes, operand| {
        axes.union(maps[operand].axis_set())
    })
}

/// The axes that `op`, from the body of a kernel, reduces. Empty for an op that is not a
/// reduction.
pub(crate) fn reduced_axes(ctx: &Context, op: Ptr<Operation>) -> AxisSet {
    op_cast::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx))
        .and_then(|reduction| reduction.reduced_axes(ctx))
        .unwrap_or(AxisSet::EMPTY)
}

// =======================================================================
// Gated Edges
// =======================================================================

/// A tensor that one scheduled op writes and another one reads. The reader has to wait for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatedEdge {
    pub producer: Ptr<Operation>,
    pub producer_result_idx: usize,
    pub consumer: Ptr<Operation>,
    pub consumer_operand_idx: usize,
}

impl GatedEdge {
    /// The edge into operand `operand_idx` of `consumer`, or `None` if the operand is ungated: an
    /// input of the graph.
    pub(crate) fn into_operand(
        ctx: &Context,
        consumer: Ptr<Operation>,
        operand_idx: usize,
    ) -> Option<Self> {
        let op = consumer.deref(ctx);
        let (producer, producer_result_idx) =
            find_producer_in_block(ctx, op.get_operand(operand_idx), op.get_parent_block()?)?;
        Some(Self {
            producer,
            producer_result_idx,
            consumer,
            consumer_operand_idx: operand_idx,
        })
    }
}

// =======================================================================
// Footprints
// =======================================================================

/// How one Task, or one stream step, covers one dimension of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimAccessPattern {
    /// The whole dimension.
    Untiled,
    /// One tile of this many elements. The last tile may be smaller.
    Tiled(i64),
}

/// What one Task of `producer` writes of its result `result_idx`, per dimension.
///
/// Returns `None` if the op or `schedule` is malformed.
pub(crate) fn producer_footprint(
    ctx: &Context,
    producer: Ptr<Operation>,
    schedule: &ScheduleAttr,
    result_idx: usize,
) -> Option<Vec<DimAccessPattern>> {
    if let Some(kernel) = Operation::get_op::<KernelOp>(producer, ctx) {
        let accesses = kernel.get_attr_out_accesses(ctx)?;
        // A Task signals once, after its last stream step, so for whoever waits it writes all of
        // a stream axis at once.
        let entries = accesses.accesses().get(result_idx)?.entries();
        return kernel_footprint(entries, schedule, WaitGranularity::Task);
    }
    op_cast::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(producer, ctx))?;
    // A structured op has one grid axis per result dimension, in order.
    let tiles = schedule.grid().iter();
    Some(
        tiles
            .map(|t| DimAccessPattern::Tiled(t.tile_size))
            .collect(),
    )
}

/// What `consumer` needs of operand `operand_idx` after one wait, per dimension.
///
/// Returns `None` if the op or `schedule` is malformed.
pub(crate) fn consumer_footprint(
    ctx: &Context,
    consumer: Ptr<Operation>,
    schedule: &ScheduleAttr,
    operand_idx: usize,
    wait: WaitGranularity,
) -> Option<Vec<DimAccessPattern>> {
    if let Some(kernel) = Operation::get_op::<KernelOp>(consumer, ctx) {
        let accesses = kernel.get_attr_in_accesses(ctx)?;
        return kernel_footprint(
            accesses.accesses().get(operand_idx)?.entries(),
            schedule,
            wait,
        );
    }
    op_cast::<dyn StructuredOpInterface>(&*Operation::get_op_dyn(consumer, ctx))?
        .operand_reads(ctx, operand_idx)
        .into_iter()
        .map(|read| match read {
            DimRead::Whole => Some(DimAccessPattern::Untiled),
            DimRead::Axis(axis) => {
                let tile = schedule.grid().get(axis)?;
                Some(DimAccessPattern::Tiled(tile.tile_size))
            }
        })
        .collect()
}

fn kernel_footprint(
    entries: &[AccessEntry],
    schedule: &ScheduleAttr,
    wait: WaitGranularity,
) -> Option<Vec<DimAccessPattern>> {
    entries
        .iter()
        .map(|&entry| match entry {
            // A position that is read at run time can be any of the dimension.
            AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => {
                Some(DimAccessPattern::Untiled)
            }
            AccessEntry::Axis(axis) => match (schedule.placement(axis)?, wait) {
                (AxisPlacement::Grid { tile }, _)
                | (AxisPlacement::Stream { tile }, WaitGranularity::StreamStep) => {
                    Some(DimAccessPattern::Tiled(tile))
                }
                (AxisPlacement::Stream { .. }, WaitGranularity::Task) => {
                    Some(DimAccessPattern::Untiled)
                }
            },
        })
        .collect()
}

/// Whether the consumer of `edge` streams over a dimension that the producer splits between its
/// Tasks. Only then can waiting per stream step start any sooner than waiting per Task.
///
/// Returns `None` if an op or a schedule is malformed.
pub(crate) fn streams_over_producer_tiles(
    ctx: &Context,
    edge: GatedEdge,
    producer_schedule: &ScheduleAttr,
    consumer_schedule: &ScheduleAttr,
) -> Option<bool> {
    let written = producer_footprint(
        ctx,
        edge.producer,
        producer_schedule,
        edge.producer_result_idx,
    )?;
    let read_after = |wait| {
        consumer_footprint(
            ctx,
            edge.consumer,
            consumer_schedule,
            edge.consumer_operand_idx,
            wait,
        )
    };
    let per_task = read_after(WaitGranularity::Task)?;
    let per_step = read_after(WaitGranularity::StreamStep)?;
    // The two differ exactly on the dimensions that a stream axis indexes.
    let mut dims = written.iter().zip(per_task.iter().zip(&per_step));
    Some(dims.any(|(written, (task, step))| *written != DimAccessPattern::Untiled && task != step))
}
