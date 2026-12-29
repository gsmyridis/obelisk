//! Lowers an `mkf.kernel` to Tasks that load tiles, compute on them and store tiles.

use std::collections::{BTreeSet, HashMap};

use common::{Combiner, Dim};
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::{kernel::KernelOp, reduce::ReduceOp},
};
use dialect_mks::{
    PhaseBody, ScheduleAttr, StreamPhases, WaitGranularity, derive_phases, position_axes,
};
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    identifier::Identifier,
    input_error_noloc,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{
    BuffersAndEvents, LowerMksErr,
    field_tiles::FieldTiles,
    task::{AxisCoords, TaskBuilder, coord_along, tile_size},
    unsupported,
};
use crate::{
    attributes::{BoundExpr, DimTileOffset, TileOffsetAttr},
    ops::{ForOp, LoadTileOp, ReadIndexOp, StoreTileOp, TileZeroOp, YieldOp},
};

/// Adds the `mkt.tasks` for `kernel` to `entry`.
///
/// Every Task runs these steps in order:
///
/// 1. Wait for the inputs that it waits for once, and read the positions that loads need.
/// 2. Load, compute and reduce as the phases of the schedule say (see
///    [`KernelTask::lower_stream`] and [`KernelTask::lower_flat`]).
/// 3. Store every output.
/// 4. Signal the Events of every output. An Event means that the Task is done, so all signals come
///    after all stores.
pub(super) fn lower_kernel(
    ctx: &mut Context,
    entry: Ptr<BasicBlock>,
    name: Identifier,
    kernel: KernelOp,
    schedule: ScheduleAttr,
    graph: &BuffersAndEvents,
) -> Result<()> {
    let malformed = || input_error_noloc!(LowerMksErr::MalformedKernel);
    let axis_extents = kernel.axis_dims(ctx).ok_or_else(malformed)?;
    let [in_accesses, out_accesses] = [
        kernel.get_attr_in_accesses(ctx),
        kernel.get_attr_out_accesses(ctx),
    ]
    .map(|attr| attr.map(|accesses| accesses.accesses().to_vec()));
    let in_accesses = in_accesses.ok_or_else(malformed)?;
    let out_accesses = out_accesses.ok_or_else(malformed)?;
    let yield_op = kernel.yield_op(ctx).ok_or_else(malformed)?;
    let out_fields: Vec<Value> = yield_op.get_operation().deref(ctx).operands().collect();

    let phases = derive_phases(ctx, kernel, &schedule);
    let tiles = FieldTiles::new(ctx, kernel, &in_accesses, &schedule)?;
    let grid = schedule.grid().iter();
    let grid_extents: Vec<Dim> = grid
        .map(|at| axis_extents[at.axis.index()].clone())
        .collect();
    let source = kernel.get_operation();
    let task = TaskBuilder::new(ctx, entry, name, source, schedule, &grid_extents, graph)?;
    let mut lowering = KernelTask {
        task,
        in_fields: kernel.get_body_block(ctx).deref(ctx).arguments().collect(),
        in_accesses,
        tiles,
        position_axes: position_axes(ctx, kernel),
        positions: HashMap::new(),
    };

    let grid_coords = lowering.task.grid_coords.clone();
    let body = lowering.task.body;
    for input in 0..lowering.in_fields.len() {
        lowering.wait_for_input(ctx, body, WaitGranularity::Task, input, &grid_coords)?;
    }
    lowering.read_positions(ctx)?;
    match &phases {
        PhaseBody::Stream(stream) => {
            lowering.lower_stream(ctx, stream, &axis_extents[stream.axis.index()])?;
        }
        PhaseBody::Flat(ops) => lowering.lower_flat(ctx, ops)?,
    }

    let KernelTask {
        task,
        tiles,
        position_axes,
        positions,
        ..
    } = lowering;
    for (output, (&field, access)) in out_fields.iter().zip(&out_accesses).enumerate() {
        let tile = tiles.get(ctx, body, field, &access.axis_ids())?;
        let (coords, offset) = tile_offset(
            access,
            &task.schedule,
            &grid_coords,
            position_axes,
            &positions,
        )?;
        let buffer = task.output(ctx, output);
        let store = StoreTileOp::new(ctx, tile, buffer, coords, offset)?;
        store.get_operation().insert_at_back(body, ctx);
    }
    for (output, access) in out_accesses.iter().enumerate() {
        task.signal_output(ctx, output, &axis_per_dim(access))?;
    }
    task.finish(ctx);
    Ok(())
}

/// The body of a kernel's Tasks while it is being built.
struct KernelTask<'a> {
    task: TaskBuilder<'a>,
    /// The kernel's inputs as its body sees them.
    in_fields: Vec<Value>,
    /// How each input is indexed.
    in_accesses: Vec<AccessMap>,
    tiles: FieldTiles,
    /// The axes that select the positions which are read at run time.
    position_axes: AxisSet,
    /// The position that the Task has read from each input that others take theirs from.
    positions: HashMap<usize, Value>,
}

impl KernelTask<'_> {
    /// Lowers a kernel that goes over one stream axis once:
    ///
    /// ```text
    /// load the inputs that do not depend on the step; prologue
    /// mkt.for k (one accumulator per reduction) {
    ///   wait and load the other inputs; elementwise ops; one step of each reduction
    /// }
    /// epilogue
    /// ```
    fn lower_stream(
        &mut self,
        ctx: &mut Context,
        stream: &StreamPhases,
        extent: &Dim,
    ) -> Result<()> {
        let [pass] = stream.passes.as_slice() else {
            return unsupported("only single-pass stream plans are supported");
        };
        let (Some(prologue), Some(step_ops), Some(epilogue)) = (
            stream.prologue.as_flat(),
            pass.body.as_flat(),
            stream.epilogue.as_flat(),
        ) else {
            return unsupported("nested stream axes are not supported");
        };
        let body = self.task.body;

        // These loads come before the loop, so that their transfers overlap with it.
        let grid_coords = self.task.grid_coords.clone();
        for input in 0..self.in_fields.len() {
            if !pass.demanded_inputs.contains(&input) && self.in_fields[input].is_used(ctx) {
                self.load_input(ctx, body, input, &grid_coords)?;
            }
        }
        for &op in prologue {
            self.tiles.lower_elementwise(ctx, body, op)?;
        }

        // The loop carries one accumulator per reduction, in body order.
        let mut totals = Vec::new();
        let mut first_accs = Vec::new();
        for &op in step_ops {
            if is_reduction(ctx, op) {
                let total = op.deref(ctx).get_result(0);
                let acc_ty = self.tiles.tile_type(ctx, total)?;
                // An accumulator starts from the value that its combiner leaves unchanged.
                let first_acc = match combiner(ctx, op) {
                    Combiner::Add => TileZeroOp::new(ctx, acc_ty),
                };
                first_acc.get_operation().insert_at_back(body, ctx);
                first_accs.push(first_acc.get_result_res(ctx));
                totals.push(total);
            }
        }
        let steps = BoundExpr::tiles_in(extent, tile_size(&self.task.schedule, stream.axis)?);
        let for_op = ForOp::new(ctx, steps, first_accs)?;
        for_op.get_operation().insert_at_back(body, ctx);
        let step = for_op.get_body_block(ctx);
        let mut step_coords = grid_coords;
        step_coords.insert(stream.axis, for_op.step_coord(ctx));

        for &input in &pass.demanded_inputs {
            let granularity = WaitGranularity::StreamStep;
            self.wait_for_input(ctx, step, granularity, input, &step_coords)?;
        }
        for &input in &pass.demanded_inputs {
            self.load_input(ctx, step, input, &step_coords)?;
        }
        let mut next_accs = Vec::with_capacity(totals.len());
        for &op in step_ops {
            if is_reduction(ctx, op) {
                // Argument 0 is the step.
                let acc = step.deref(ctx).get_argument(1 + next_accs.len());
                next_accs.push(self.tiles.lower_reduction(ctx, step, op, acc)?);
            } else {
                self.tiles.lower_elementwise(ctx, step, op)?;
            }
        }
        let end = YieldOp::new(ctx, next_accs);
        end.get_operation().insert_at_back(step, ctx);

        let results: Vec<Value> = for_op.get_operation().deref(ctx).results().collect();
        for (total, tile) in totals.into_iter().zip(results) {
            self.tiles.insert(total, tile);
        }
        for &op in epilogue {
            self.tiles.lower_elementwise(ctx, body, op)?;
        }
        Ok(())
    }

    /// Lowers a kernel without a stream axis: loads every input that the body uses, then runs `ops`.
    fn lower_flat(&mut self, ctx: &mut Context, ops: &[Ptr<Operation>]) -> Result<()> {
        let body = self.task.body;
        let grid_coords = self.task.grid_coords.clone();
        for input in 0..self.in_fields.len() {
            if self.in_fields[input].is_used(ctx) {
                self.load_input(ctx, body, input, &grid_coords)?;
            }
        }
        for &op in ops {
            self.tiles.lower_elementwise(ctx, body, op)?;
        }
        Ok(())
    }

    /// Reads the positions that the loads of the Task need. The schedule gives each Task one per
    /// input, so this happens once, before the loop.
    fn read_positions(&mut self, ctx: &mut Context) -> Result<()> {
        let indices: BTreeSet<usize> = self
            .in_accesses
            .iter()
            .flat_map(AccessMap::index_operands)
            .collect();
        for input in indices {
            let coords = &self.task.grid_coords;
            let mut operands = Vec::new();
            let mut entries = Vec::new();
            for axis in axis_per_dim(&self.in_accesses[input]) {
                entries.push(match axis {
                    None => DimTileOffset::Zero,
                    Some(axis) => {
                        operands.push(coord_along(coords, axis)?);
                        DimTileOffset::Index {
                            arg_idx: operands.len() - 1,
                        }
                    }
                });
            }
            let buffer = self.task.input(ctx, input);
            let read = ReadIndexOp::new(ctx, buffer, operands, TileOffsetAttr::new(entries))?;
            read.get_operation().insert_at_back(self.task.body, ctx);
            self.positions.insert(input, read.get_result_index(ctx));
        }
        Ok(())
    }

    /// Adds the wait for `input` to `block`, if there is one per `granularity`.
    fn wait_for_input(
        &self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        granularity: WaitGranularity,
        input: usize,
        coords: &AxisCoords,
    ) -> Result<()> {
        let axes = axis_per_dim(&self.in_accesses[input]);
        self.task
            .wait_for_input(ctx, block, granularity, input, &axes, coords)
    }

    /// Adds the load of the tile of `input` at `coords` to `block`.
    fn load_input(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        input: usize,
        coords: &AxisCoords,
    ) -> Result<()> {
        let access = &self.in_accesses[input];
        let schedule = &self.task.schedule;
        let (coords, offset) = tile_offset(
            access,
            schedule,
            coords,
            self.position_axes,
            &self.positions,
        )?;
        let field = self.in_fields[input];
        let tile_ty = self.tiles.tile_type(ctx, field)?;
        let buffer = self.task.input(ctx, input);
        let load = LoadTileOp::new(ctx, buffer, coords, offset, tile_ty)?;
        load.get_operation().insert_at_back(block, ctx);
        self.tiles.insert(field, load.get_result_tile(ctx));
        Ok(())
    }
}

/// Where the tile at `coords` starts in a buffer that is indexed by `access`: the coordinate
/// operands, and how to compute the offset from them.
///
/// Of the dimensions that `position_axes` index, the tile has only the last one, as
/// [`FieldTiles`] explains. `positions` are those that were read for each input.
fn tile_offset(
    access: &AccessMap,
    schedule: &ScheduleAttr,
    coords: &AxisCoords,
    position_axes: AxisSet,
    positions: &HashMap<usize, Value>,
) -> Result<(Vec<Value>, TileOffsetAttr)> {
    let is_position_axis = |entry: &AccessEntry| match entry {
        AccessEntry::Axis(axis) => position_axes.contains(*axis),
        AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => false,
    };
    let last = access.entries().iter().rposition(is_position_axis);
    let mut operands = Vec::new();
    let mut entries = Vec::with_capacity(access.entries().len());
    for (dim, entry) in access.entries().iter().enumerate() {
        let arg_idx = operands.len();
        entries.push(match *entry {
            AccessEntry::PinnedZero => DimTileOffset::Zero,
            AccessEntry::Gathered { operand } => {
                operands.push(positions[&operand]);
                DimTileOffset::Index { arg_idx }
            }
            AccessEntry::Axis(axis) => {
                operands.push(coord_along(coords, axis)?);
                if is_position_axis(entry) && Some(dim) != last {
                    DimTileOffset::Index { arg_idx }
                } else {
                    let stride = tile_size(schedule, axis)?;
                    DimTileOffset::Scaled { arg_idx, stride }
                }
            }
        });
    }
    Ok((operands, TileOffsetAttr::new(entries)))
}

/// The axis that indexes each tensor dimension, or `None` if none does: the dimension has size 1, or
/// its positions are read.
fn axis_per_dim(access: &AccessMap) -> Vec<Option<AxisId>> {
    let entries = access.entries().iter();
    entries
        .map(|&entry| match entry {
            AccessEntry::Axis(axis) => Some(axis),
            AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => None,
        })
        .collect()
}

fn is_reduction(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_cast::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx)).is_some()
}

/// How the reduction `op` combines elements. A contraction sums its products.
fn combiner(ctx: &Context, op: Ptr<Operation>) -> Combiner {
    Operation::get_op::<ReduceOp>(op, ctx).map_or(Combiner::Add, |r| r.combiner(ctx))
}
