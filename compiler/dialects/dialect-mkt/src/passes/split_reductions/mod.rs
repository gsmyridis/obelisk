//! Shares the reduction of a Task among several SMs, when a graph has too few Tasks to keep every SM
//! busy.
//!
//! In small-batch decode a matrix product has a single row of tiles, so its grid can be smaller than
//! the number of SMs, and the idle SMs read no weights. This pass turns such a grid of Tasks into
//! two:
//!
//! ```text
//! @k       <grid = [M, N]>       loads, reduces, finishes and signals
//!
//! @k_parts <grid = [M, N, S]>    part s reduces its share, stores the f32 partial results and
//!                                signals the Event of its Task, which fires after all S parts
//! @k_merge <grid = [M, N]>       waits for that Event, adds the parts in the order 0..S, finishes
//!                                and signals what @k signalled
//! ```
//!
//! Adding in a fixed order makes the result independent of which part finishes first.
//!
//! What is shared depends on the Task. For a matrix product it is the stream loop over the summed
//! axis (Split-K, `split_k.rs`). For decode attention it is the cached tokens (Split-KV), and for
//! wide argmax rows the columns (Split-Argmax), both in `split_structured.rs`. Tasks of any other
//! form stay whole.
//!
//! **Requires** a graph that passes [`verify_mkt_graph`], with matrix products in Stage B.
//! **Guarantees** that the result passes it too, so races between parts and merges are ruled out
//! like all others. `@k_merge` directly follows `@k_parts`, both say that they are `split_from @k`,
//! and the merge is in Stage A: it reads and writes HBM without SMEM pages.

mod split_k;
mod split_structured;

#[cfg(test)]
mod tests;

use common::{DType, Device, Dim};
use pliron::{
    basic_block::BasicBlock,
    builtin::{attributes::IdentifierAttr, op_interfaces::SymbolOpInterface},
    context::{Context, Ptr},
    identifier::Identifier,
    input_err_noloc,
    irbuild::{
        IRStatus,
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    linked_list::ContainsLinkedList,
    location::Location,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{
        BoundExpr, DimEventCoord, DimTriggerCount, EventCoordAttr, GridBoundsAttr,
        TriggerCountsAttr,
    },
    ops::{AllocBufferOp, EventSignalOp, EventWaitOp, EventsOp, ForOp, GraphOp, TasksOp, YieldOp},
    passes::without_repeats,
    types::{EventsType, HbmBufferType},
    verify::verify_mkt_graph,
};

// =======================================================================
// Configuration and Errors
// =======================================================================

/// When to split, and into how many parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitConfig {
    /// How many SMs there are to keep busy.
    pub num_sms: u32,
    /// The most parts of one matrix product Task. `1` turns Split-K off.
    pub max_split_k: u32,
    /// The fewest rows per Task of a matrix product that is split. A Task with fewer rows has few
    /// columns too, because its schedule already gives every SM a Task.
    pub min_split_k_rows: u32,
    /// The most parts of one attention Task. `1` turns Split-KV off.
    pub max_split_kv: u32,
    /// The most parts of one argmax Task. `1` turns Split-Argmax off.
    pub max_split_argmax: u32,
    /// The fewest columns that a part of an argmax Task scans.
    pub min_argmax_cols: u32,
}

/// Reasons why a graph cannot be split.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SplitReductionsErr {
    #[error("split config `{field}` must be > 0")]
    ZeroConfig { field: &'static str },
}

impl SplitConfig {
    fn validate(&self) -> Result<()> {
        let fields = [
            ("num_sms", self.num_sms),
            ("max_split_k", self.max_split_k),
            ("max_split_kv", self.max_split_kv),
            ("max_split_argmax", self.max_split_argmax),
            ("min_argmax_cols", self.min_argmax_cols),
        ];
        match fields.into_iter().find(|&(_, value)| value == 0) {
            Some((field, _)) => input_err_noloc!(SplitReductionsErr::ZeroConfig { field }),
            None => Ok(()),
        }
    }

    /// How many SMs there are for each Task of `grid`, or `None` if its size is symbolic.
    fn sms_per_task(&self, grid: &[BoundExpr]) -> Option<i64> {
        let mut num_tasks: i64 = 1;
        for bound in grid {
            let BoundExpr::Static(n) = bound else {
                return None;
            };
            num_tasks = num_tasks.checked_mul(*n)?;
        }
        Some(i64::from(self.num_sms) / num_tasks)
    }
}

// =======================================================================
// Entry Point
// =======================================================================

/// Splits every `mkt.tasks` in `graph` that has fewer Tasks than there are SMs, if it can be split.
///
/// # Errors
///
/// Returns an error if `config` has a zero, or if `graph` fails [`verify_mkt_graph`] before or
/// after.
pub fn split_reductions(
    ctx: &mut Context,
    graph: GraphOp,
    config: &SplitConfig,
) -> Result<IRStatus> {
    config.validate()?;
    verify_mkt_graph(ctx, graph)?;

    let ops = graph.get_entry_block(ctx).deref(ctx).iter(ctx);
    let all_tasks: Vec<TasksOp> = ops
        .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
        .collect();
    let mut status = IRStatus::Unchanged;
    for tasks in all_tasks {
        if split_k::split(ctx, tasks, config)? || split_structured::split(ctx, tasks, config)? {
            Operation::erase(tasks.get_operation(), ctx);
            status = IRStatus::Changed;
        }
    }

    if status == IRStatus::Changed {
        verify_mkt_graph(ctx, graph)?;
    }
    Ok(status)
}

// =======================================================================
// The Two New `mkt.tasks`
// =======================================================================

/// A new `mkt.tasks` that takes over some of the work of an old one.
struct NewTasks {
    op: TasksOp,
    body: Ptr<BasicBlock>,
    /// Its grid coordinates.
    coords: Vec<Value>,
    /// The block arguments for the graph values that the old Tasks did not have.
    added: Vec<Value>,
    /// From what the body of the old Tasks can see to what stands for it here.
    map: IrMapping,
}

impl NewTasks {
    /// Adds a `mkt.tasks` before `old`, which computes the same tiles: the first axes of `grid` are
    /// those of `old`. It receives the operands of `old` whose block arguments are in `kept`, and
    /// the graph values `added`.
    fn new(
        ctx: &mut Context,
        old: TasksOp,
        suffix: &str,
        grid: Vec<BoundExpr>,
        kept: &[Value],
        added: &[Value],
    ) -> Result<Self> {
        let old_body = old.get_body_block(ctx);
        let old_args: Vec<Value> = old_body.deref(ctx).arguments().collect();
        let old_operands: Vec<Value> = old.get_operation().deref(ctx).operands().collect();
        let old_rank = old_args.len() - old_operands.len();
        let (old_coords, old_values) = old_args.split_at(old_rank);
        let (kept_args, kept_operands): (Vec<Value>, Vec<Value>) = old_values
            .iter()
            .zip(old_operands)
            .filter(|(arg, _)| kept.contains(arg))
            .unzip();

        let old_name = old.get_symbol_name(ctx);
        let name = format!("{old_name}_{suffix}");
        let name = Identifier::try_from(name).expect("a suffix keeps an identifier valid");
        let rank = grid.len();
        let operands = [&kept_operands[..], added].concat();
        let op = TasksOp::new(ctx, name, operands, GridBoundsAttr::new(grid))?;
        op.set_attr_split_from(ctx, IdentifierAttr::new(old_name));
        op.get_operation().insert_before(ctx, old.get_operation());

        let body = op.get_body_block(ctx);
        let mut coords: Vec<Value> = body.deref(ctx).arguments().collect();
        let mut values = coords.split_off(rank);
        let added = values.split_off(kept_args.len());
        let mut map = IrMapping::new();
        let old_to_new = old_coords.iter().zip(&coords);
        for (&from, &to) in old_to_new.chain(kept_args.iter().zip(&values)) {
            map.map_value(from, to);
        }
        Ok(Self {
            op,
            body,
            coords,
            added,
            map,
        })
    }

    /// Ends the body. Ops without a location get that of `old`, so that an error about them leads to
    /// the same line of the model.
    fn finish(self, ctx: &mut Context, old: TasksOp) {
        let end = YieldOp::new(ctx, vec![]);
        end.get_operation().insert_at_back(self.body, ctx);
        let loc = old.loc(ctx);
        locate(ctx, self.op.get_operation(), &loc);
    }
}

/// Gives `op` and the ops inside of it the location `loc`, unless they have one.
fn locate(ctx: &Context, op: Ptr<Operation>, loc: &Location) {
    if op.deref(ctx).loc().is_unknown() {
        op.deref_mut(ctx).set_loc(loc.clone());
    }
    for region in op.deref(ctx).regions() {
        for block in region.deref(ctx).iter(ctx) {
            for inner in block.deref(ctx).iter(ctx) {
                locate(ctx, inner, loc);
            }
        }
    }
}

/// Copies `op` to the end of `block`. `map` says what stands for its operands there, and learns what
/// stands for its results.
fn copy(ctx: &mut Context, block: Ptr<BasicBlock>, op: Ptr<Operation>, map: &mut IrMapping) {
    let mut rewriter = IRRewriter::<DummyListener>::default();
    clone_operation(op, ctx, &mut rewriter, map).insert_at_back(block, ctx);
}

/// What `ops` and the loops among them use, each value once.
fn values_used(ctx: &Context, ops: &[Ptr<Operation>]) -> Vec<Value> {
    fn visit(ctx: &Context, op: Ptr<Operation>, used: &mut Vec<Value>) {
        used.extend(op.deref(ctx).operands());
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            for inner in for_op.get_body_block(ctx).deref(ctx).iter(ctx) {
                visit(ctx, inner, used);
            }
        }
    }
    let mut used = Vec::new();
    for &op in ops {
        visit(ctx, op, &mut used);
    }
    without_repeats(used)
}

// =======================================================================
// What the Parts and the Merge Share
// =======================================================================

/// Adds a buffer for partial results before `tasks`. `dtype` is that of the reduction.
fn add_buffer(
    ctx: &mut Context,
    tasks: TasksOp,
    shape: Vec<Dim>,
    dtype: DType,
    device: Device,
) -> Value {
    let ty = HbmBufferType::get(ctx, shape, dtype, device);
    let alloca = AllocBufferOp::new(ctx, ty);
    let op = alloca.get_operation();
    op.insert_before(ctx, tasks.get_operation());
    locate(ctx, op, &tasks.loc(ctx));
    alloca.get_result_buf(ctx)
}

/// Adds one Event per Task of the 2D `grid` before `tasks`, each of which fires after `parts`
/// signals.
///
/// The third dimension has one Event for all parts. It is there because the verifier wants a
/// dimension to count the Tasks that a signal does not tell apart.
fn add_part_events(
    ctx: &mut Context,
    tasks: TasksOp,
    grid: &[BoundExpr; 2],
    parts: i64,
) -> Result<Value> {
    let [m, n] = grid.clone();
    let ty = EventsType::get(ctx, vec![m, n, BoundExpr::Static(1)]);
    let triggers = [1, 1, parts.unsigned_abs()].map(DimTriggerCount::Uniform);
    let events = EventsOp::new(ctx, ty, TriggerCountsAttr::new(triggers.into()))?;
    let op = events.get_operation();
    op.insert_before(ctx, tasks.get_operation());
    locate(ctx, op, &tasks.loc(ctx));
    Ok(events.get_result_events(ctx))
}

/// Which of the Events of [`add_part_events`] belongs to the Task at coordinates `c0` and `c1`.
fn part_event_coord() -> EventCoordAttr {
    let of_grid = |arg_idx| DimEventCoord::Div {
        arg_idx,
        divisor: 1,
    };
    EventCoordAttr::new(vec![of_grid(0), of_grid(1), DimEventCoord::Zero])
}

fn signal_part(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    events: Value,
    [row, col]: [Value; 2],
) -> Result<()> {
    let signal = EventSignalOp::new(ctx, events, vec![row, col], part_event_coord())?;
    signal.get_operation().insert_at_back(block, ctx);
    Ok(())
}

fn wait_for_parts(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    events: Value,
    [row, col]: [Value; 2],
) -> Result<()> {
    let wait = EventWaitOp::new(ctx, events, vec![row, col], part_event_coord())?;
    wait.get_operation().insert_at_back(block, ctx);
    Ok(())
}

/// The grid of `tasks` if it has two axes.
fn grid_2d(ctx: &Context, tasks: TasksOp) -> Option<[BoundExpr; 2]> {
    let grid = tasks.get_attr_grid(ctx).expect("verified TasksOp has grid");
    grid.bounds().to_vec().try_into().ok()
}
