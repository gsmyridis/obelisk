//! The part of an `mkt.tasks` that does not depend on what the Tasks compute: grid, operands,
//! Event waits and Event signals.

use std::collections::HashMap;

use common::Dim;
use dialect_mkf::axis::AxisId;
use dialect_mks::{EdgeEvents, EventSpan, ScheduleAttr, WaitGranularity};
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    identifier::Identifier,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{BuffersAndEvents, LowerMksErr};
use crate::{
    attributes::{BoundExpr, DimEventCoord, EventCoordAttr, GridBoundsAttr},
    ops::{EventSignalOp, EventWaitOp, TasksOp, YieldOp},
};

/// The coordinate of a Task, or of a stream step in it, along each axis.
pub(super) type AxisCoords = HashMap<AxisId, Value>;

/// Builds the `mkt.tasks` of one scheduled op.
pub(super) struct TaskBuilder<'a> {
    graph: &'a BuffersAndEvents,
    /// The op of the `mkg.graph` that the Tasks compute.
    source: Ptr<Operation>,
    pub(super) schedule: ScheduleAttr,
    /// The body of the `mkt.tasks`.
    pub(super) body: Ptr<BasicBlock>,
    /// The body argument for each operand of the `mkt.tasks`.
    args: HashMap<Value, Value>,
    /// The grid coordinates of the Task.
    pub(super) grid_coords: AxisCoords,
}

impl<'a> TaskBuilder<'a> {
    /// Adds an `mkt.tasks` with an empty body to `entry`. `grid_extents[i]` is the size of the axis
    /// that `schedule.grid()[i]` tiles.
    pub(super) fn new(
        ctx: &mut Context,
        entry: Ptr<BasicBlock>,
        name: Identifier,
        source: Ptr<Operation>,
        schedule: ScheduleAttr,
        grid_extents: &[Dim],
        graph: &'a BuffersAndEvents,
    ) -> Result<Self> {
        let grid = schedule.grid().iter().zip(grid_extents);
        let grid = grid
            .map(|(at, extent)| BoundExpr::tiles_in(extent, at.tile_size))
            .collect();
        let operands = graph.task_operands(ctx, source);
        let tasks = TasksOp::new(ctx, name, operands.clone(), GridBoundsAttr::new(grid))?;
        tasks.get_operation().insert_at_back(entry, ctx);

        let body = tasks.get_body_block(ctx);
        let mut body_args = body.deref(ctx).arguments().collect::<Vec<_>>().into_iter();
        let axes = schedule.grid().iter().map(|at| at.axis);
        let grid_coords = axes.zip(body_args.by_ref()).collect();
        let args = operands.into_iter().zip(body_args).collect();
        Ok(Self {
            graph,
            source,
            schedule,
            body,
            args,
            grid_coords,
        })
    }

    /// The buffer of operand `index` of the source op, as the body sees it.
    pub(super) fn input(&self, ctx: &Context, index: usize) -> Value {
        self.args[&self.graph.buffers[&self.source.deref(ctx).get_operand(index)]]
    }

    /// The buffer of result `index` of the source op, as the body sees it.
    pub(super) fn output(&self, ctx: &Context, index: usize) -> Value {
        self.args[&self.graph.buffers[&self.source.deref(ctx).get_result(index)]]
    }

    /// Adds the wait for operand `index` to `block`, if the schedule asks for one per `granularity`.
    ///
    /// `axes` has the axis that indexes each dimension of the operand, or `None` if the Task reads
    /// the whole dimension.
    pub(super) fn wait_for_input(
        &self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        granularity: WaitGranularity,
        index: usize,
        axes: &[Option<AxisId>],
        coords: &AxisCoords,
    ) -> Result<()> {
        if let Some((edge, events)) = self.graph.incoming.get(&(self.source, index))
            && edge.wait_granularity == granularity
        {
            let (coords, coord) = self.event_coords(edge, axes, coords)?;
            let wait = EventWaitOp::new(ctx, self.args[events], coords, coord)?;
            wait.get_operation().insert_at_back(block, ctx);
        }
        Ok(())
    }

    /// Signals every Event that waits for this Task's part of result `index`. `axes` has the axis
    /// that indexes each dimension of the result.
    pub(super) fn signal_output(
        &self,
        ctx: &mut Context,
        index: usize,
        axes: &[Option<AxisId>],
    ) -> Result<()> {
        for (edge, events) in self.graph.outgoing_events(self.source, index) {
            let (coords, coord) = self.event_coords(edge, axes, &self.grid_coords)?;
            let signal = EventSignalOp::new(ctx, self.args[events], coords, coord)?;
            signal.get_operation().insert_at_back(self.body, ctx);
        }
        Ok(())
    }

    /// Ends the body.
    pub(super) fn finish(self, ctx: &mut Context) {
        let end = YieldOp::new(ctx, vec![]);
        end.get_operation().insert_at_back(self.body, ctx);
    }

    /// The Event of `edge` that covers the tile at `coords`: its coordinate operands, and how to
    /// compute the Event from them.
    fn event_coords(
        &self,
        edge: &EdgeEvents,
        axes: &[Option<AxisId>],
        coords: &AxisCoords,
    ) -> Result<(Vec<Value>, EventCoordAttr)> {
        let mut operands = Vec::new();
        let mut entries = Vec::with_capacity(edge.dims.len());
        for (dim, &axis) in edge.dims.iter().zip(axes) {
            let (EventSpan::Tiled(span), Some(axis)) = (dim.span, axis) else {
                entries.push(DimEventCoord::Zero);
                continue;
            };
            let tile = tile_size(&self.schedule, axis)?;
            // The event plan makes a span a multiple of the tile sizes on both sides.
            debug_assert!(span % tile == 0);
            entries.push(DimEventCoord::Div {
                arg_idx: operands.len(),
                divisor: span / tile,
            });
            operands.push(coord_along(coords, axis)?);
        }
        Ok((operands, EventCoordAttr::new(entries)))
    }
}

/// The coordinate along `axis`.
pub(super) fn coord_along(coords: &AxisCoords, axis: AxisId) -> Result<Value> {
    let coord = coords.get(&axis).copied();
    coord.ok_or_else(|| input_error_noloc!(LowerMksErr::UnmappedAxis { axis }))
}

/// The tile size of `axis`.
pub(super) fn tile_size(schedule: &ScheduleAttr, axis: AxisId) -> Result<i64> {
    let placement = schedule.placement(axis);
    let placement = placement.ok_or_else(|| input_error_noloc!(LowerMksErr::UnmappedAxis { axis }));
    Ok(placement?.tile())
}
