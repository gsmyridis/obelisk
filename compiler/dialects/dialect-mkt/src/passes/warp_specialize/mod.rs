//! From Stage A to Stage B: splits the sequential body of each `mkt.tasks` into a loader, a
//! consumer and a storer that run at the same time.
//!
//! In Stage A a Task loads, computes and stores in turn. After this pass, transfers overlap with
//! math: the loader fills SMEM pages ahead of the consumer, and the storer drains the outputs. The
//! three share data only through channels. `stage_a` takes a Task body apart, this file decides
//! the channels and `roles` writes the roles.
//!
//! Tasks that are already specialized, and Tasks that run a structured op, stay as they are.

use common::TypeExt;
use pliron::{
    context::{Context, Ptr},
    input_err_noloc, input_error_noloc,
    irbuild::IRStatus,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::RoleBudget,
    ops::{ChannelOp, GraphOp, LoadTileOp, TasksOp},
    types::{PageType, TileType},
    verify::{is_task_structured, is_task_warp_specialized, verify_mkt_graph},
};

mod roles;
mod stage_a;
use stage_a::StageATask;

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Reasons why a graph cannot be specialized.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WarpSpecializeErr {
    #[error("WarpSpecialize expects an mkt.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
    #[error("warp specialization config `{field}` must be > 0")]
    ZeroConfig { field: &'static str },
    #[error("task needs {needed} bytes of SMEM even at input depth 1, budget is {budget}")]
    SmemBudgetExceeded { needed: u64, budget: u64 },
    #[error("unsupported Stage-A task structure for warp specialization: {detail}")]
    UnsupportedTaskShape { detail: &'static str },
}

fn unsupported<T>(detail: &'static str) -> Result<T> {
    input_err_noloc!(WarpSpecializeErr::UnsupportedTaskShape { detail })
}

// =======================================================================
// Configuration
// =======================================================================

/// The tunable parameters of the pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpSpecializeConfig {
    /// How many pages each channel from loader to consumer has if it is fed once per stream step.
    /// An input that is loaded once per Task gets one page.
    pub input_channel_depth: u32,
    /// How many pages each channel from consumer to storer has.
    pub output_channel_depth: u32,
    pub loader: RoleBudget,
    pub consumer: RoleBudget,
    pub storer: RoleBudget,
    /// How many bytes of SMEM the pages of one Task may use. A Task that needs more gets the
    /// deepest input channels that fit. `None` means no limit.
    pub smem_budget: Option<u64>,
}

impl Default for WarpSpecializeConfig {
    fn default() -> Self {
        Self {
            input_channel_depth: 4,
            output_channel_depth: 2,
            loader: RoleBudget::new(1, 40),
            consumer: RoleBudget::new(8, 232),
            storer: RoleBudget::new(1, 40),
            smem_budget: None,
        }
    }
}

impl WarpSpecializeConfig {
    fn validate(&self) -> Result<()> {
        let fields = [
            ("input_channel_depth", self.input_channel_depth),
            ("output_channel_depth", self.output_channel_depth),
            ("loader.warps", self.loader.warps),
            ("loader.regs", self.loader.regs),
            ("consumer.warps", self.consumer.warps),
            ("consumer.regs", self.consumer.regs),
            ("storer.warps", self.storer.warps),
            ("storer.regs", self.storer.regs),
        ];
        match fields.into_iter().find(|&(_, value)| value == 0) {
            Some((field, _)) => input_err_noloc!(WarpSpecializeErr::ZeroConfig { field }),
            None => Ok(()),
        }
    }
}

// =======================================================================
// Entry Point and Pass
// =======================================================================

/// Specializes every `mkt.tasks` in `graph` that is still in Stage A.
///
/// # Errors
///
/// Returns an error if `config` has a zero, if a Task has a shape that is not supported or does not
/// fit the SMEM budget, or if `graph` fails [`verify_mkt_graph`] before or after.
pub fn warp_specialize_graph(
    ctx: &mut Context,
    graph: GraphOp,
    config: &WarpSpecializeConfig,
) -> Result<IRStatus> {
    config.validate()?;
    verify_mkt_graph(ctx, graph)?;

    let ops = graph.get_entry_block(ctx).deref(ctx).iter(ctx);
    let stage_a_tasks: Vec<TasksOp> = ops
        .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
        .filter(|&t| !is_task_warp_specialized(ctx, t) && !is_task_structured(ctx, t))
        .collect();
    for &tasks in &stage_a_tasks {
        specialize_tasks(ctx, tasks, config)?;
    }

    verify_mkt_graph(ctx, graph)?;
    Ok(if stage_a_tasks.is_empty() {
        IRStatus::Unchanged
    } else {
        IRStatus::Changed
    })
}

/// [`warp_specialize_graph`] as a Pliron [`Pass`].
#[derive(Debug, Default)]
pub struct WarpSpecialize {
    config: WarpSpecializeConfig,
}

impl WarpSpecialize {
    /// Creates the pass.
    pub const fn new(config: WarpSpecializeConfig) -> Self {
        Self { config }
    }
}

impl Pass for WarpSpecialize {
    fn name(&self) -> &str {
        "warp-specialize-mkt"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(WarpSpecializeErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = warp_specialize_graph(ctx, graph, &self.config)?;
        Ok(result)
    }
}

// =======================================================================
// One `mkt.tasks`
// =======================================================================

fn specialize_tasks(
    ctx: &mut Context,
    tasks: TasksOp,
    config: &WarpSpecializeConfig,
) -> Result<()> {
    let task = StageATask::parse(ctx, tasks)?;
    let old_ops: Vec<Ptr<Operation>> = tasks.get_body_block(ctx).iter(ctx).collect();

    let channels = TaskChannels::new(ctx, &task, config)?;
    roles::emit_loader(ctx, &task, &channels, config.loader)?;
    roles::emit_consumer(ctx, &task, &channels, config.consumer)?;
    roles::emit_storer(ctx, &task, &channels, config.storer)?;

    // Backwards, because an op can only be erased when nothing uses its results.
    for op in old_ops.into_iter().rev().filter(|&op| op != task.end) {
        Operation::erase(op, ctx);
    }
    Ok(())
}

// =======================================================================
// Channels
// =======================================================================

/// The channels of one Task: one per loaded and one per stored tile.
struct TaskChannels {
    /// From loader to consumer, fed once per stream step.
    step: Vec<ChannelOp>,
    /// From loader to consumer, fed once per Task.
    once: Vec<ChannelOp>,
    /// From consumer to storer.
    out: Vec<ChannelOp>,
}

impl TaskChannels {
    fn new(ctx: &mut Context, task: &StageATask, config: &WarpSpecializeConfig) -> Result<Self> {
        let loaded = |loads: &[LoadTileOp]| -> Vec<Value> {
            loads.iter().map(|load| load.get_result_tile(ctx)).collect()
        };
        let step = loaded(&task.stream.loads);
        let once = loaded(&task.loads);
        let out: Vec<Value> = task.stores.iter().map(|store| store.tile(ctx)).collect();

        let other_bytes = tile_bytes(ctx, &once)?
            + tile_bytes(ctx, &out)? * u64::from(config.output_channel_depth);
        let input_depth = choose_input_depth(config, tile_bytes(ctx, &step)?, other_bytes)?;
        Ok(Self {
            step: create_channels(ctx, &step, input_depth, task.end)?,
            once: create_channels(ctx, &once, 1, task.end)?,
            out: create_channels(ctx, &out, config.output_channel_depth, task.end)?,
        })
    }
}

/// The deepest input channels, up to the configured depth, that fit the SMEM budget. Each unit of
/// depth takes `bytes_per_depth`, and the other channels take `other_bytes`.
fn choose_input_depth(
    config: &WarpSpecializeConfig,
    bytes_per_depth: u64,
    other_bytes: u64,
) -> Result<u32> {
    let Some(budget) = config.smem_budget else {
        return Ok(config.input_channel_depth);
    };
    let needed = |depth: u32| other_bytes + bytes_per_depth * u64::from(depth);
    let mut depths = (1..=config.input_channel_depth).rev();
    depths
        .find(|&depth| needed(depth) <= budget)
        .ok_or_else(|| {
            input_error_noloc!(WarpSpecializeErr::SmemBudgetExceeded {
                needed: needed(1),
                budget,
            })
        })
}

/// The bytes that one page for each of `tiles` takes.
fn tile_bytes(ctx: &Context, tiles: &[Value]) -> Result<u64> {
    tiles.iter().try_fold(0, |sum, &tile| {
        let tile = TileType::of_value(ctx, tile)?;
        let elements: i64 = tile.shape().iter().product();
        Ok(sum + elements as u64 * tile.dtype().size_bytes() as u64)
    })
}

/// Adds one channel per tile before `end`, with `depth` pages that hold such a tile.
fn create_channels(
    ctx: &mut Context,
    tiles: &[Value],
    depth: u32,
    end: Ptr<Operation>,
) -> Result<Vec<ChannelOp>> {
    let mut channels = Vec::with_capacity(tiles.len());
    for &tile in tiles {
        let page_ty = {
            let tile = TileType::of_value(ctx, tile)?;
            PageType::get(ctx, tile.shape().to_vec(), tile.dtype())
        };
        let channel = ChannelOp::new(ctx, depth, page_ty);
        channel.get_operation().insert_before(ctx, end);
        channels.push(channel);
    }
    Ok(channels)
}
