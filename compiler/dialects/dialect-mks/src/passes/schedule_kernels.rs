//! `ScheduleKernels`: gives every op of a graph a schedule built from a few numbers.
//!
//! The pass decides which axes go to `grid` and which to `stream`. The tile sizes come from the
//! caller in a [`ScheduleConfig`], because the best ones depend on the GPU and the batch size.
//! `docs/TileSelection.md` explains what limits them.

use std::collections::HashMap;

use common::{Dim, TypeExt, ceil_div};
use dialect_mkf::{
    axis::{AxisId, AxisSet},
    ops::{ContractOp, kernel::KernelOp},
};
use dialect_mkg::{
    interfaces::{GridTile, StructuredOpInterface},
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use pliron::{
    context::{Context, Ptr},
    input_err_noloc,
    irbuild::IRStatus,
    op::{Op, op_cast},
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    analysis::{
        events::align_edge,
        footprint::{GatedEdge, reduced_axes, streams_over_producer_tiles},
    },
    attributes::{
        AxisCluster, AxisTile, ScheduleAttr, WaitGranularity, op_schedule, remove_op_schedule,
        set_op_schedule,
    },
    verify::verify_scheduled_graph,
};

#[cfg(test)]
mod tests;

// =======================================================================
// Errors & Configuration
// =======================================================================

/// Reasons why [`schedule_graph`] and [`ScheduleKernels`] cannot build a schedule.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleKernelsErr {
    #[error("ScheduleKernels expects an mkg.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
    #[error("op `{op_name}` inside mkg.graph is not a lowered mkf.kernel")]
    UnloweredOpInGraph { op_name: String },
    #[error("mkf.kernel header is malformed (cannot derive axis extents or accesses)")]
    MalformedKernel,
    #[error("a structured op must split each result dimension by a static tile size")]
    UnschedulableStructuredOp,
    #[error("schedule config `{field}` must be > 0, got {value}")]
    NonPositiveConfigTile { field: &'static str, value: i64 },
}

/// The numbers that [`schedule_graph`] builds schedules from.
///
/// `M` and `N` are the rows and columns of a kernel's result: its last two grid axes. A kernel
/// with a single grid axis has only `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleConfig {
    /// Tile size of the grid axes before `M` and `N`.
    pub tile_batch: i64,
    /// Tile size of `M`.
    pub tile_m: i64,
    /// Tile size of `N`.
    pub tile_n: i64,
    /// Rows per Task of a structured op (lookup, attention, argmax), whose rows are independent.
    /// One row per Task spreads a batch over as many SMs as possible. A symbolic batch uses
    /// `tile_m` instead.
    pub tile_row: i64,
    /// Tile size of every stream axis, such as the reduction axis `K` of a matrix product.
    pub tile_k: i64,
    /// How many SMs split a Task's tile along `M`. 1 means a Task runs on one SM.
    pub cluster_m: i64,
    /// How many SMs split a Task's tile along `N`.
    pub cluster_n: i64,
    /// Whether to wait per stream step wherever the Events allow it. Otherwise each Task waits
    /// once for everything it reads.
    pub enable_stream_step_wait: bool,
    /// Wider tiles for kernels that have enough columns, if there are any.
    pub many_cols: Option<ManyColumnTiles>,
    /// Tiles for the matrix products that have few rows, if they get tiles of their own. A kernel
    /// that `many_cols` applies to does not get them.
    pub few_rows: Option<FewRowTiles>,
}

/// The width of Tasks in kernels with many columns.
///
/// Narrow Tasks give more SMs something to do. A kernel with enough columns keeps all SMs busy
/// with wider ones too, and then has fewer of them to start and to finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManyColumnTiles {
    /// The fewest columns, known at compile time, of such a kernel.
    pub min_cols: i64,
    /// Tile size of `N`.
    pub tile_n: i64,
}

/// Tiles for matrix products with so few rows that the left operand of a whole Task fits in SMEM.
///
/// A Task then computes all rows, and the columns are divided so that every SM gets as many Tasks,
/// one if they are not too wide. Reading weights is what takes the time of such a product, so it
/// is what the SMs should share.
///
/// A product gets these tiles if its sizes are static and within the limits below, and if its
/// right operands are inputs of the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FewRowTiles {
    /// The most rows.
    pub max_rows: i64,
    /// The most elements of the left operand, over all rows.
    pub max_lhs_elems: i64,
    /// How many SMs there are to share the columns.
    pub num_sms: i64,
    /// `N` is a multiple of this.
    pub tile_n_step: i64,
    /// The most columns of a Task. A product that needs more gets several Tasks per SM.
    pub max_tile_n: i64,
    /// The most steps of the reduction axis that are streamed at once.
    pub max_tile_k: i64,
    /// The most elements of a tile of the right operand. Wide Tasks stream fewer steps at once.
    pub max_rhs_elems: i64,
    /// The most steps for each column of a Task.
    ///
    /// A Task with few columns and many steps loads and multiplies its weights in small pieces,
    /// which takes longer than reading them from memory. General tiles are wider there, because
    /// they divide the steps among several Tasks and merge the partial results.
    pub max_steps_per_column: i64,
    /// The most elements of the left operand for each column of a Task, for the same reason.
    /// Every Task loads the whole operand, and dividing the steps divides it as well.
    pub max_lhs_elems_per_column: i64,
}

impl Default for ScheduleConfig {
    /// `128 × 128` tiles streamed 64 at a time, on one SM.
    ///
    /// `tile_n` is a multiple of `tile_k`, so a kernel that streams over the columns of another
    /// one waits for a single Task per stream step, whatever the batch size. Both operands of a
    /// product have tiles of `128 × 64` elements, which is 16 KB in `f16`.
    fn default() -> Self {
        Self {
            tile_batch: 1,
            tile_m: 128,
            tile_n: 128,
            tile_row: 1,
            tile_k: 64,
            cluster_m: 1,
            cluster_n: 1,
            enable_stream_step_wait: true,
            many_cols: None,
            few_rows: None,
        }
    }
}

impl ScheduleConfig {
    fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("tile_batch", self.tile_batch),
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("tile_row", self.tile_row),
            ("tile_k", self.tile_k),
            ("cluster_m", self.cluster_m),
            ("cluster_n", self.cluster_n),
        ]
        .into_iter()
        .chain(self.many_cols.iter().flat_map(|many| {
            [
                ("many_cols.min_cols", many.min_cols),
                ("many_cols.tile_n", many.tile_n),
            ]
        }))
        .chain(self.few_rows.iter().flat_map(|few| {
            [
                ("few_rows.max_rows", few.max_rows),
                ("few_rows.max_lhs_elems", few.max_lhs_elems),
                ("few_rows.num_sms", few.num_sms),
                ("few_rows.tile_n_step", few.tile_n_step),
                ("few_rows.max_tile_n", few.max_tile_n),
                ("few_rows.max_tile_k", few.max_tile_k),
                ("few_rows.max_rhs_elems", few.max_rhs_elems),
                ("few_rows.max_steps_per_column", few.max_steps_per_column),
                (
                    "few_rows.max_lhs_elems_per_column",
                    few.max_lhs_elems_per_column,
                ),
            ]
        })) {
            if value <= 0 {
                return input_err_noloc!(ScheduleKernelsErr::NonPositiveConfigTile {
                    field,
                    value
                });
            }
        }
        Ok(())
    }
}

// =======================================================================
// Pass
// =======================================================================

/// Attaches a schedule to every kernel and structured op of `graph` and verifies the result.
///
/// Returns [`IRStatus::Unchanged`] if every op already had the schedule that `config` leads to.
///
/// # Errors
///
/// Returns an error if `config` has a size that is not positive, if `graph` still has `mkg` ops
/// that `mkf` lowers, or if [`verify_scheduled_graph`] rejects the schedules. The ops then keep
/// the schedules they had, so the caller can try another `config`.
pub fn schedule_graph(
    ctx: &mut Context,
    graph: GraphOp,
    config: &ScheduleConfig,
) -> Result<IRStatus> {
    config.validate()?;

    let mut ops: Vec<Ptr<Operation>> = Vec::new();
    let mut schedules: HashMap<Ptr<Operation>, ScheduleAttr> = HashMap::new();
    for op in graph.get_entry_block(ctx).iter(ctx) {
        if Operation::is_op::<OutputOp>(op, ctx) {
            continue;
        }
        let mut schedule = build_schedule(ctx, op, config)?;
        // Producers come first in the block, so their schedules are known here.
        if config.enable_stream_step_wait {
            for operand_idx in 0..op.deref(ctx).get_num_operands() {
                if let Some(edge) = GatedEdge::into_operand(ctx, op, operand_idx)
                    && can_wait_per_stream_step(ctx, edge, &schedules[&edge.producer], &schedule)
                {
                    schedule = schedule.with_wait(operand_idx, WaitGranularity::StreamStep);
                }
            }
        }
        ops.push(op);
        schedules.insert(op, schedule);
    }

    let mut replaced: Vec<(Ptr<Operation>, Option<ScheduleAttr>)> = Vec::new();
    for op in ops {
        let schedule = schedules.remove(&op).expect("inserted above");
        let current = op_schedule(ctx, op);
        if current.as_ref() != Some(&schedule) {
            set_op_schedule(ctx, op, schedule);
            replaced.push((op, current));
        }
    }

    if let Err(err) = verify_scheduled_graph(ctx, graph) {
        for (op, previous) in replaced {
            match previous {
                Some(schedule) => set_op_schedule(ctx, op, schedule),
                None => remove_op_schedule(ctx, op),
            }
        }
        return Err(err);
    }

    Ok(if replaced.is_empty() {
        IRStatus::Unchanged
    } else {
        IRStatus::Changed
    })
}

/// Pass that runs [`schedule_graph`] on an `mkg.graph`. It comes after kernels are fused.
#[derive(Debug, Default)]
pub struct ScheduleKernels {
    pub config: ScheduleConfig,
}

impl ScheduleKernels {
    /// Creates the pass with the given sizes.
    pub const fn new(config: ScheduleConfig) -> Self {
        Self { config }
    }
}

impl Pass for ScheduleKernels {
    fn name(&self) -> &str {
        "schedule-mkf-kernels"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(ScheduleKernelsErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = schedule_graph(ctx, graph, &self.config)?;
        Ok(result)
    }
}

// =======================================================================
// Building One Schedule
// =======================================================================

/// Builds the schedule of `op`, without a `wait` clause.
fn build_schedule(
    ctx: &Context,
    op: Ptr<Operation>,
    config: &ScheduleConfig,
) -> Result<ScheduleAttr> {
    if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
        return build_kernel_schedule(ctx, kernel, config);
    }
    let op_dyn = Operation::get_op_dyn(op, ctx);
    if let Some(structured) = op_cast::<dyn StructuredOpInterface>(&*op_dyn) {
        return build_structured_schedule(ctx, op, structured.grid_tiles(ctx), config);
    }
    let op_name = Operation::get_opid(op, ctx).to_string();
    verify_err!(
        op.deref(ctx).loc(),
        ScheduleKernelsErr::UnloweredOpInGraph { op_name }
    )
}

/// Puts every axis into `grid` that may go there, and the others into `stream`.
///
/// A grid axis must be in every output (rule S3) and must not be reduced (rule S2).
fn build_kernel_schedule(
    ctx: &Context,
    kernel: KernelOp,
    config: &ScheduleConfig,
) -> Result<ScheduleAttr> {
    let malformed = || verify_error!(kernel.loc(ctx), ScheduleKernelsErr::MalformedKernel);
    let dims = kernel.axis_dims(ctx).ok_or_else(malformed)?;
    let out_accesses = kernel.get_attr_out_accesses(ctx).ok_or_else(malformed)?;
    let output_axes = out_accesses.accesses().iter().map(|a| a.axis_set());
    let in_every_output = output_axes.reduce(AxisSet::intersection);
    let mut grid_set = in_every_output.unwrap_or(AxisSet::EMPTY);
    for op in kernel.get_body_block(ctx).iter(ctx) {
        grid_set = grid_set.difference(reduced_axes(ctx, op));
    }

    let axes = (0..).take(dims.len());
    let axes = axes.map(|i| AxisId::new(i).expect("a verified kernel has few enough axes"));
    let (grid_tiles, stream_axes): (Vec<AxisId>, Vec<AxisId>) =
        axes.partition(|&axis| grid_set.contains(axis));

    let many_cols = config.many_cols.filter(|many| {
        matches!(grid_tiles[..], [.., _, n]
            if matches!(dims[n.index()], Dim::Static(cols) if cols >= many.min_cols))
    });
    if many_cols.is_none()
        && let Some(few) = &config.few_rows
        && let ([m, n], [k]) = (&grid_tiles[..], &stream_axes[..])
        && let Some(tiles) = few_row_tiles(ctx, kernel, [*m, *n, *k], few)
    {
        let [m, n, k] = tiles;
        return Ok(ScheduleAttr::new(vec![m, n], vec![k]));
    }

    let tile_n = many_cols.map_or(config.tile_n, |many| many.tile_n);
    let mut grid = Vec::with_capacity(grid_tiles.len());
    let mut cluster = Vec::new();
    for (i, &axis) in grid_tiles.iter().enumerate() {
        let (tile, sms) = match grid_tiles.len() - i {
            1 if i > 0 => (tile_n, config.cluster_n),
            1 | 2 => (config.tile_m, config.cluster_m),
            _ => (config.tile_batch, 1),
        };
        grid.push(AxisTile::new(axis, tile));
        if sms > 1 {
            cluster.push(AxisCluster::new(axis, sms));
        }
    }
    let stream = stream_axes.into_iter();
    let stream = stream.map(|axis| AxisTile::new(axis, config.tile_k));

    Ok(ScheduleAttr::new(grid, stream.collect()).with_cluster(cluster))
}

/// The tiles of the axes `[M, N, K]` of `kernel`, if it is a matrix product that `few` applies to.
fn few_row_tiles(
    ctx: &Context,
    kernel: KernelOp,
    [m, n, k]: [AxisId; 3],
    few: &FewRowTiles,
) -> Option<[AxisTile; 3]> {
    let op = kernel.get_operation();
    let body = kernel.get_body_block(ctx).iter(ctx);
    let products = body.filter(|op| Operation::is_op::<ContractOp>(*op, ctx));
    if products.count() == 0 {
        return None;
    }
    // Whatever is streamed without the rows is a right operand.
    let accesses = kernel.get_attr_in_accesses(ctx)?;
    let mut inputs = accesses.accesses().iter().map(|a| a.axis_set()).enumerate();
    if inputs.any(|(i, axes)| {
        axes.contains(k) && !axes.contains(m) && GatedEdge::into_operand(ctx, op, i).is_some()
    }) {
        return None;
    }

    let dims = kernel.axis_dims(ctx)?;
    let extent = |axis: AxisId| match dims[axis.index()] {
        Dim::Static(extent) => Some(extent),
        Dim::Symbolic(_) => None,
    };
    let (rows, cols, steps) = (extent(m)?, extent(n)?, extent(k)?);
    let ceil_div = |num: i64, den: i64| ceil_div(num.into(), den.into()) as i64;
    if rows > few.max_rows || rows.checked_mul(steps)? > few.max_lhs_elems {
        return None;
    }
    // Rounds up, so that the last round of Tasks is not only for the columns that are left over.
    let tasks_per_sm = ceil_div(cols, few.max_tile_n.checked_mul(few.num_sms)?);
    let tile_n = ceil_div(cols, tasks_per_sm * few.num_sms);
    let tile_n = ceil_div(tile_n, few.tile_n_step) * few.tile_n_step;
    if steps > few.max_steps_per_column.checked_mul(tile_n)?
        || rows * steps > few.max_lhs_elems_per_column.checked_mul(tile_n)?
    {
        return None;
    }
    // The largest power of two that keeps a tile of the right operand within its limit.
    let tile_k = 1 << (few.max_rhs_elems / tile_n).max(1).ilog2();
    Some([
        AxisTile::new(m, rows),
        AxisTile::new(n, tile_n),
        AxisTile::new(k, few.max_tile_k.min(tile_k)),
    ])
}

/// Builds the schedule of a structured op, which has one grid axis per result dimension and no
/// stream axes.
fn build_structured_schedule(
    ctx: &Context,
    op: Ptr<Operation>,
    axes: Vec<GridTile>,
    config: &ScheduleConfig,
) -> Result<ScheduleAttr> {
    let unschedulable = || {
        verify_error!(
            op.deref(ctx).loc(),
            ScheduleKernelsErr::UnschedulableStructuredOp
        )
    };
    let result = op.deref(ctx).get_result(0);
    let shape = TensorType::of_value(ctx, result)?.shape().to_vec();
    if axes.len() != shape.len() {
        return Err(unschedulable());
    }
    let grid = (0..)
        .zip(axes.into_iter().zip(shape))
        .map(|(i, (axis, extent))| {
            let tile = match (axis, extent) {
                (GridTile::Any, Dim::Static(_)) => config.tile_row,
                // The next kernel waits for `tile_m` rows at once. With fewer rows per Task the
                // number of Tasks to wait for would depend on the symbol.
                (GridTile::Any, Dim::Symbolic(_)) => config.tile_m,
                (GridTile::Fixed(n), _) | (GridTile::Whole, Dim::Static(n)) => n,
                (GridTile::Whole, Dim::Symbolic(_)) => return Err(unschedulable()),
            };
            Ok(AxisTile::new(AxisId::id(i), tile))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ScheduleAttr::new(grid, vec![]))
}

/// Whether waiting per stream step on `edge` is both useful and possible with constant trigger
/// counts.
fn can_wait_per_stream_step(
    ctx: &Context,
    edge: GatedEdge,
    producer_schedule: &ScheduleAttr,
    consumer_schedule: &ScheduleAttr,
) -> bool {
    let useful = streams_over_producer_tiles(ctx, edge, producer_schedule, consumer_schedule);
    let step = WaitGranularity::StreamStep;
    useful == Some(true)
        && align_edge(ctx, edge, producer_schedule, consumer_schedule, step).is_ok()
}
