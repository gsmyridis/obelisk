//! Stage B intra-SM warp specialization pass (`WarpSpecialize` /
//! `warp_specialize_graph`).
//!
//! Refines each unspecialized Stage-A [`TasksOp`] inside a [`GraphOp`]
//! into bounded FIFO [`ChannelOp`]s and isolated `@loader`, `@consumer`, and
//! `@storer` [`RoleOp`]s with linear SMEM pages and explicit async tokens
//! (Design Criteria 3, 4, 5, and 8).
//!
//! Idempotent: running `WarpSpecialize` on an already-specialized graph skips
//! specialized tasks and returns [`IRStatus::Unchanged`].

use std::collections::HashMap;

use common::TypeExt;
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    ident,
    identifier::Identifier,
    input_err_noloc, input_error_noloc,
    irbuild::{
        IRStatus,
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{BoundExpr, PadFill, RoleConfigAttr, RoleKind},
    ops::{
        ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, EventSignalOp,
        EventWaitOp, ForOp, GraphOp, LoadAsyncOp, LoadTileOp, MmaAsyncOp, MmaOp, ReadPageOp,
        RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, TasksOp, TileReduceOp, TileZeroOp, WaitOp,
        WritePageOp, YieldOp, is_tile_math,
    },
    types::{PageType, TileType},
    verify::{is_task_structured, is_task_warp_specialized, verify_mkt_graph},
};

// =======================================================================
// Configuration & Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WarpSpecErr {
    #[error("WarpSpecialize expects an mkt.graph op, got `{op_name}`")]
    NotAGraphOp { op_name: String },
    #[error("warp specialization config `{field}` must be > 0, got {value}")]
    NonPositiveConfig { field: &'static str, value: u32 },
    #[error("task needs {needed} bytes of SMEM even at input depth 1, budget is {budget}")]
    SmemBudgetExceeded { needed: u64, budget: u64 },
    #[error("unsupported Stage-A task structure for warp specialization: {detail}")]
    UnsupportedTaskShape { detail: &'static str },
}

/// Warp count and per-thread register budget for one [`RoleOp`] (Criteria 4 & 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleBudget {
    pub warps: u32,
    pub regs: u32,
}

impl RoleBudget {
    pub const fn new(warps: u32, regs: u32) -> Self {
        Self { warps, regs }
    }
}

/// Tunable intra-SM warp specialization parameters (Design Criterion 8).
///
/// Channel depths, warp counts, and per-thread register budgets stay explicit
/// parameters rather than constants baked into the pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpSpecConfig {
    /// FIFO page capacity for each `@loader → @consumer` channel that is fed once
    /// per stream step. Inputs loaded once per Task get one page.
    pub input_channel_depth: u32,
    /// FIFO page capacity for each `@consumer → @storer` output channel.
    pub output_channel_depth: u32,
    /// Warp count and register budget for `@loader`.
    pub loader: RoleBudget,
    /// Warp count and register budget for `@consumer`.
    pub consumer: RoleBudget,
    /// Warp count and register budget for `@storer`.
    pub storer: RoleBudget,
    /// Bytes of SMEM the pages of one Task may use. A Task that needs more gets
    /// the deepest input channels that fit. `None` means no limit.
    pub smem_budget: Option<u64>,
}

impl Default for WarpSpecConfig {
    /// Hopper/Blackwell 1-loader / 8-consumer / 1-storer default (4-stage input
    /// FIFO, 2-stage output FIFO).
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

impl WarpSpecConfig {
    fn validate(&self) -> Result<()> {
        let checks = [
            ("input_channel_depth", self.input_channel_depth),
            ("output_channel_depth", self.output_channel_depth),
            ("loader.warps", self.loader.warps),
            ("loader.regs", self.loader.regs),
            ("consumer.warps", self.consumer.warps),
            ("consumer.regs", self.consumer.regs),
            ("storer.warps", self.storer.warps),
            ("storer.regs", self.storer.regs),
        ];
        for (field, value) in checks {
            if value == 0 {
                return input_err_noloc!(WarpSpecErr::NonPositiveConfig { field, value });
            }
        }
        Ok(())
    }
}

// =======================================================================
// Entry Point & Pliron Pass Wrapper
// =======================================================================

/// Refines every unspecialized Stage-A [`TasksOp`] in `graph` into Stage B
/// (`mkt.channel` + isolated `@loader`, `@consumer`, `@storer` roles) and
/// verifies the resulting graph against `T1–T5`.
pub fn warp_specialize_graph(
    ctx: &mut Context,
    graph: GraphOp,
    config: &WarpSpecConfig,
) -> Result<IRStatus> {
    config.validate()?;
    verify_mkt_graph(ctx, graph)?;

    let entry = graph.get_entry_block(ctx);
    let tasks: Vec<TasksOp> = entry
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
        .collect();

    let mut changed = false;
    for task in tasks {
        if is_task_warp_specialized(ctx, task) || is_task_structured(ctx, task) {
            continue;
        }
        specialize_task(ctx, task, config)?;
        changed = true;
    }

    verify_mkt_graph(ctx, graph)?;
    Ok(if changed {
        IRStatus::Changed
    } else {
        IRStatus::Unchanged
    })
}

/// Pliron [`Pass`] wrapper around [`warp_specialize_graph`].
#[derive(Debug, Default)]
pub struct WarpSpecialize {
    pub config: WarpSpecConfig,
}

impl WarpSpecialize {
    pub const fn new(config: WarpSpecConfig) -> Self {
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
            return input_err_noloc!(WarpSpecErr::NotAGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = warp_specialize_graph(ctx, graph, &self.config)?;
        Ok(result)
    }
}

// =======================================================================
// Per-Task Stage-A → Stage-B Rewrite
// =======================================================================

/// The outer values a role receives as operands, without duplicates.
#[derive(Default)]
struct CapturedArgs {
    operands: Vec<Value>,
}

impl CapturedArgs {
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, v: Value) {
        if !self.operands.contains(&v) {
            self.operands.push(v);
        }
    }

    fn add_all(&mut self, values: impl IntoIterator<Item = Value>) {
        for v in values {
            self.add(v);
        }
    }
}

/// A Stage-A Task body, split into what each role takes over.
///
/// ```text
/// event_wait*                              -> loader
/// load_tile* (once per Task)               -> loader, consumer pops them last
/// tile math*, tile_zero*                   -> consumer
/// for { event_wait*, load_tile*            -> loader
///       (mma | tile_reduce | math)* }      -> consumer
/// tile math*                               -> consumer
/// store_tile*, event_signal*               -> storer
/// ```
struct StageATask {
    waits: Vec<EventWaitOp>,
    loads: Vec<LoadTileOp>,
    zeros: Vec<TileZeroOp>,
    /// Tile math outside the loop, in program order.
    math: Vec<Ptr<Operation>>,
    stream: StreamLoop,
    stores: Vec<StoreTileOp>,
    signals: Vec<EventSignalOp>,
    end: Ptr<Operation>,
}

struct StreamLoop {
    op: ForOp,
    waits: Vec<EventWaitOp>,
    loads: Vec<LoadTileOp>,
    mmas: Vec<MmaOp>,
    /// Everything else, including `tile_reduce`, in program order.
    math: Vec<Ptr<Operation>>,
}

fn unsupported<T>(detail: &'static str) -> Result<T> {
    input_err_noloc!(WarpSpecErr::UnsupportedTaskShape { detail })
}

impl StageATask {
    fn parse(ctx: &Context, task: TasksOp) -> Result<Self> {
        let mut waits = Vec::new();
        let mut loads = Vec::new();
        let mut zeros = Vec::new();
        let mut math = Vec::new();
        let mut stream = None;
        let mut stores = Vec::new();
        let mut signals = Vec::new();
        let mut end = None;
        for op in task.get_body_block(ctx).iter(ctx) {
            if let Some(o) = Operation::get_op::<EventWaitOp>(op, ctx) {
                waits.push(o);
            } else if let Some(o) = Operation::get_op::<LoadTileOp>(op, ctx) {
                loads.push(o);
            } else if let Some(o) = Operation::get_op::<TileZeroOp>(op, ctx) {
                zeros.push(o);
            } else if is_tile_math(ctx, op) {
                math.push(op);
            } else if let Some(o) = Operation::get_op::<ForOp>(op, ctx) {
                if stream.replace(StreamLoop::parse(ctx, o)?).is_some() {
                    return unsupported("multiple stream loops in one task are not supported");
                }
            } else if let Some(o) = Operation::get_op::<StoreTileOp>(op, ctx) {
                stores.push(o);
            } else if let Some(o) = Operation::get_op::<EventSignalOp>(op, ctx) {
                signals.push(o);
            } else if Operation::is_op::<YieldOp>(op, ctx) {
                end = Some(op);
            } else {
                return unsupported("unexpected Stage-A op at task top level");
            }
        }
        let Some(stream) = stream else {
            return unsupported("Stage-A task missing mkt.for stream loop");
        };
        Ok(Self {
            waits,
            loads,
            zeros,
            math,
            stream,
            stores,
            signals,
            end: end.expect("verified TasksOp has a terminator"),
        })
    }
}

impl StreamLoop {
    fn parse(ctx: &Context, op: ForOp) -> Result<Self> {
        let body = op.get_body_block(ctx);
        let mut this = Self {
            op,
            waits: Vec::new(),
            loads: Vec::new(),
            mmas: Vec::new(),
            math: Vec::new(),
        };
        for inner in body.iter(ctx) {
            if let Some(o) = Operation::get_op::<EventWaitOp>(inner, ctx) {
                this.waits.push(o);
            } else if let Some(o) = Operation::get_op::<LoadTileOp>(inner, ctx) {
                this.loads.push(o);
            } else if let Some(o) = Operation::get_op::<MmaOp>(inner, ctx) {
                this.mmas.push(o);
            } else if is_tile_math(ctx, inner) {
                this.math.push(inner);
            } else if !Operation::is_op::<YieldOp>(inner, ctx) {
                return unsupported("unexpected op inside Stage-A mkt.for");
            }
        }
        if this.mmas.is_empty() {
            return unsupported("Stage-A mkt.for missing mkt.mma");
        }
        this.check_accumulators(ctx)?;
        Ok(this)
    }

    /// Every loop-carried tile must be a running sum: read only by one reduction,
    /// whose result is what the loop passes on. Then the reductions of one step
    /// are independent and may overlap.
    fn check_accumulators(&self, ctx: &Context) -> Result<()> {
        let body = self.op.get_body_block(ctx);
        let next: Vec<Value> = {
            let tail = body
                .deref(ctx)
                .get_tail()
                .expect("verified ForOp has yield");
            tail.deref(ctx).operands().collect()
        };
        let mut sums: HashMap<Value, Value> = self
            .mmas
            .iter()
            .map(|m| (m.get_operand_accum(ctx), m.get_result_res(ctx)))
            .collect();
        for &op in &self.math {
            if let Some(o) = Operation::get_op::<TileReduceOp>(op, ctx) {
                sums.insert(o.get_operand_accum(ctx), o.get_result_res(ctx));
            }
        }
        for (acc, next) in body.deref(ctx).arguments().skip(1).zip(next) {
            if sums.get(&acc) != Some(&next) || acc.num_uses(ctx) != 1 {
                return unsupported(
                    "every value carried by the stream loop must be the running sum of one reduction",
                );
            }
        }
        Ok(())
    }

    fn load_index(&self, ctx: &Context, tile: Value) -> Option<usize> {
        self.loads
            .iter()
            .position(|ld| ld.get_result_tile(ctx) == tile)
    }
}

/// Creates one channel of `depth` pages per tile.
fn emit_channels(
    ctx: &mut Context,
    tiles: &[Value],
    depth: u32,
    mark: Ptr<Operation>,
) -> Result<Vec<ChannelOp>> {
    tiles
        .iter()
        .map(|&tile| {
            let page_ty = {
                let t = TileType::of_value(ctx, tile)?;
                PageType::get(ctx, t.shape().to_vec(), t.dtype())
            };
            let ch = ChannelOp::new(ctx, depth, page_ty)?;
            ch.get_operation().insert_before(ctx, mark);
            Ok(ch)
        })
        .collect()
}

fn tile_bytes(ctx: &Context, tiles: &[Value]) -> Result<u64> {
    tiles.iter().try_fold(0, |sum, &tile| {
        let t = TileType::of_value(ctx, tile)?;
        let elements: i64 = t.shape().iter().product();
        Ok(sum + elements as u64 * t.dtype().size_bytes() as u64)
    })
}

/// The deepest input channels, up to the configured depth, that fit the budget.
fn choose_input_depth(
    config: &WarpSpecConfig,
    per_step: u64,
    once: u64,
    output: u64,
) -> Result<u32> {
    let fixed = once + output * u64::from(config.output_channel_depth);
    let Some(budget) = config.smem_budget else {
        return Ok(config.input_channel_depth);
    };
    (1..=config.input_channel_depth)
        .rev()
        .find(|&d| fixed + per_step * u64::from(d) <= budget)
        .ok_or_else(|| {
            input_error_noloc!(WarpSpecErr::SmemBudgetExceeded {
                needed: fixed + per_step,
                budget,
            })
        })
}

fn specialize_task(ctx: &mut Context, task: TasksOp, config: &WarpSpecConfig) -> Result<()> {
    let parsed = StageATask::parse(ctx, task)?;
    let top_ops: Vec<Ptr<Operation>> = task.get_body_block(ctx).iter(ctx).collect();

    let result = |ctx: &Context, ld: &LoadTileOp| ld.get_result_tile(ctx);
    let step_tiles: Vec<Value> = parsed.stream.loads.iter().map(|l| result(ctx, l)).collect();
    let once_tiles: Vec<Value> = parsed.loads.iter().map(|l| result(ctx, l)).collect();
    let out_tiles: Vec<Value> = parsed.stores.iter().map(|s| s.tile(ctx)).collect();
    let depth = choose_input_depth(
        config,
        tile_bytes(ctx, &step_tiles)?,
        tile_bytes(ctx, &once_tiles)?,
        tile_bytes(ctx, &out_tiles)?,
    )?;
    let channels = Channels {
        step: emit_channels(ctx, &step_tiles, depth, parsed.end)?,
        once: emit_channels(ctx, &once_tiles, 1, parsed.end)?,
        out: emit_channels(ctx, &out_tiles, config.output_channel_depth, parsed.end)?,
    };

    emit_loader(ctx, &parsed, &channels, config.loader)?;
    emit_consumer(ctx, &parsed, &channels, config.consumer)?;
    emit_storer(ctx, &parsed, &channels, config.storer)?;

    // Erase the replaced Stage-A ops (reverse order so uses are gone first).
    for &op in top_ops.iter().rev() {
        if op != parsed.end {
            Operation::erase(op, ctx);
        }
    }
    Ok(())
}

struct Channels {
    /// Fed once per stream step.
    step: Vec<ChannelOp>,
    /// Fed once per Task.
    once: Vec<ChannelOp>,
    out: Vec<ChannelOp>,
}

/// Creates a role that receives `operands` and returns a map from each of them to
/// its block argument.
fn emit_role(
    ctx: &mut Context,
    name: Identifier,
    kind: RoleKind,
    budget: RoleBudget,
    operands: CapturedArgs,
    mark: Ptr<Operation>,
) -> Result<(Ptr<BasicBlock>, IrMapping)> {
    let cfg = RoleConfigAttr::new(kind, budget.warps, budget.regs);
    let role = RoleOp::new(ctx, name, cfg, operands.operands.clone())?;
    role.get_operation().insert_before(ctx, mark);
    let entry = role.get_entry_block(ctx);
    let mut map = IrMapping::new();
    for (i, &outer) in operands.operands.iter().enumerate() {
        map.map_value(outer, entry.deref(ctx).get_argument(i));
    }
    Ok((entry, map))
}

fn mapped(map: &IrMapping, v: Value) -> Result<Value> {
    match map.lookup_value(v) {
        Some(v) => Ok(v),
        None => unsupported("a role reads a value that no channel carries to it"),
    }
}

/// Clones `op` to the end of `block` with its operands renamed through `map`.
fn replay(
    ctx: &mut Context,
    op: Ptr<Operation>,
    map: &mut IrMapping,
    block: Ptr<BasicBlock>,
) -> Result<()> {
    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    for v in operands {
        mapped(map, v)?;
    }
    let mut rewriter = IRRewriter::<DummyListener>::default();
    clone_operation(op, ctx, &mut rewriter, map).insert_at_back(block, ctx);
    Ok(())
}

fn emit_loader(
    ctx: &mut Context,
    task: &StageATask,
    channels: &Channels,
    budget: RoleBudget,
) -> Result<()> {
    let old_step = task.stream.op.step_coord(ctx);
    let mut caps = CapturedArgs::new();
    for w in task.waits.iter().chain(&task.stream.waits) {
        caps.add(w.event(ctx));
        caps.add_all(w.coord_operands(ctx).into_iter().filter(|&c| c != old_step));
    }
    for ld in task.loads.iter().chain(&task.stream.loads) {
        caps.add(ld.gbuf(ctx));
        caps.add_all(
            ld.coord_operands(ctx)
                .into_iter()
                .filter(|&c| c != old_step),
        );
    }
    let txs = |ctx: &Context, chs: &[ChannelOp]| -> Vec<Value> {
        chs.iter().map(|ch| ch.get_result_tx(ctx)).collect()
    };
    let (step_txs, once_txs) = (txs(ctx, &channels.step), txs(ctx, &channels.once));
    caps.add_all(step_txs.iter().chain(&once_txs).copied());

    let name = ident!("loader");
    let (entry, mut map) = emit_role(ctx, name, RoleKind::Loader, budget, caps, task.end)?;
    for w in &task.waits {
        replay(ctx, w.get_operation(), &mut map, entry)?;
    }
    // Start the once-per-Task transfers first: the consumer needs those pages
    // last, so they have the whole loop to arrive.
    for (ld, &tx) in task.loads.iter().zip(&once_txs) {
        emit_load(ctx, ld, tx, &map, entry)?;
    }

    let bound = loop_bound(ctx, task.stream.op);
    let l_for = ForOp::new(ctx, bound, vec![])?;
    l_for.get_operation().insert_at_back(entry, ctx);
    let body = l_for.get_body_block(ctx);
    map.map_value(old_step, l_for.step_coord(ctx));
    for w in &task.stream.waits {
        replay(ctx, w.get_operation(), &mut map, body)?;
    }
    for (ld, &tx) in task.stream.loads.iter().zip(&step_txs) {
        emit_load(ctx, ld, tx, &map, body)?;
    }
    YieldOp::new(ctx, vec![])
        .get_operation()
        .insert_at_back(body, ctx);
    RoleEndOp::new(ctx)
        .get_operation()
        .insert_at_back(entry, ctx);
    Ok(())
}

/// `ch_acquire`, `load_async`, `ch_push_async`: hands the page over in flight.
fn emit_load(
    ctx: &mut Context,
    ld: &LoadTileOp,
    tx: Value,
    map: &IrMapping,
    block: Ptr<BasicBlock>,
) -> Result<()> {
    let tx = mapped(map, tx)?;
    let gbuf = mapped(map, ld.gbuf(ctx))?;
    let coords = ld
        .coord_operands(ctx)
        .into_iter()
        .map(|c| mapped(map, c))
        .collect::<Result<Vec<_>>>()?;
    let offset = ld.get_attr_offset(ctx).expect("verified LoadTileOp");
    let pad = ld
        .get_attr_pad(ctx)
        .map(|a| a.fill())
        .unwrap_or(PadFill::Zero);

    let acq = ChAcquireOp::new(ctx, tx)?;
    acq.get_operation().insert_at_back(block, ctx);
    let load = LoadAsyncOp::new(ctx, gbuf, acq.get_result_page(ctx), coords, offset, pad)?;
    load.get_operation().insert_at_back(block, ctx);
    let (page, token) = (load.get_result_page(ctx), load.get_result_token(ctx));
    ChPushAsyncOp::new(ctx, tx, page, token)?
        .get_operation()
        .insert_at_back(block, ctx);
    Ok(())
}

fn loop_bound(ctx: &Context, op: ForOp) -> BoundExpr {
    op.get_attr_bound(ctx)
        .expect("verified ForOp has bound")
        .bound()
        .clone()
}

/// Reads `page` as a tile, naming the page anew.
fn emit_read(ctx: &mut Context, page: &mut Value, block: Ptr<BasicBlock>) -> Result<Value> {
    let read = ReadPageOp::new(ctx, *page)?;
    read.get_operation().insert_at_back(block, ctx);
    *page = read.get_result_out_page(ctx);
    Ok(read.get_result_tile(ctx))
}

fn emit_consumer(
    ctx: &mut Context,
    task: &StageATask,
    channels: &Channels,
    budget: RoleBudget,
) -> Result<()> {
    let mut caps = CapturedArgs::new();
    let step_rxs: Vec<Value> = rx_ends(ctx, &channels.step);
    let once_rxs: Vec<Value> = rx_ends(ctx, &channels.once);
    let out_txs: Vec<Value> = channels
        .out
        .iter()
        .map(|ch| ch.get_result_tx(ctx))
        .collect();
    caps.add_all(step_rxs.iter().chain(&once_rxs).chain(&out_txs).copied());

    let name = ident!("consumer");
    let (entry, mut map) = emit_role(ctx, name, RoleKind::Consumer, budget, caps, task.end)?;
    for zero in &task.zeros {
        replay(ctx, zero.get_operation(), &mut map, entry)?;
    }
    emit_consumer_loop(ctx, task, &step_rxs, &mut map, entry)?;

    // Epilogue. A once-per-Task page stays held until the outputs are written, so
    // a target can read it from SMEM instead of copying it to registers.
    let mut once_pages = Vec::with_capacity(once_rxs.len());
    for (ld, &rx) in task.loads.iter().zip(&once_rxs) {
        let rx = mapped(&map, rx)?;
        let pop = ChPopOp::new(ctx, rx)?;
        pop.get_operation().insert_at_back(entry, ctx);
        let mut page = pop.get_result_page(ctx);
        let tile = emit_read(ctx, &mut page, entry)?;
        map.map_value(ld.get_result_tile(ctx), tile);
        once_pages.push((rx, page));
    }
    for &op in &task.math {
        replay(ctx, op, &mut map, entry)?;
    }
    for (store, &tx) in task.stores.iter().zip(&out_txs) {
        let tx = mapped(&map, tx)?;
        let tile = mapped(&map, store.tile(ctx))?;
        let acq = ChAcquireOp::new(ctx, tx)?;
        acq.get_operation().insert_at_back(entry, ctx);
        let write = WritePageOp::new(ctx, tile, acq.get_result_page(ctx))?;
        write.get_operation().insert_at_back(entry, ctx);
        ChPushOp::new(ctx, tx, write.get_result_out_page(ctx))?
            .get_operation()
            .insert_at_back(entry, ctx);
    }
    for (rx, page) in once_pages {
        ChReleaseOp::new(ctx, rx, page)?
            .get_operation()
            .insert_at_back(entry, ctx);
    }
    RoleEndOp::new(ctx)
        .get_operation()
        .insert_at_back(entry, ctx);
    Ok(())
}

/// Emits one iteration as: pop every page, start every MMA, do the other tile
/// math while they run, then wait and release.
fn emit_consumer_loop(
    ctx: &mut Context,
    task: &StageATask,
    step_rxs: &[Value],
    map: &mut IrMapping,
    entry: Ptr<BasicBlock>,
) -> Result<()> {
    let stream = &task.stream;
    let inits = {
        let operands: Vec<Value> = stream.op.get_operation().deref(ctx).operands().collect();
        operands
            .into_iter()
            .map(|v| mapped(map, v))
            .collect::<Result<Vec<_>>>()?
    };
    let bound = loop_bound(ctx, stream.op);
    let c_for = ForOp::new(ctx, bound, inits)?;
    c_for.get_operation().insert_at_back(entry, ctx);
    let body = c_for.get_body_block(ctx);
    let old_args: Vec<Value> = stream
        .op
        .get_body_block(ctx)
        .deref(ctx)
        .arguments()
        .collect();
    for (i, &old) in old_args.iter().enumerate() {
        map.map_value(old, body.deref(ctx).get_argument(i));
    }

    let mut pages = Vec::with_capacity(step_rxs.len());
    for &rx in step_rxs {
        let pop = ChPopOp::new(ctx, mapped(map, rx)?)?;
        pop.get_operation().insert_at_back(body, ctx);
        pages.push(pop.get_result_page(ctx));
    }

    // Start the MMAs. A page that feeds several of them passes through each.
    let mut last_reader = vec![None; pages.len()];
    let mut in_flight = Vec::with_capacity(stream.mmas.len());
    for (m, mma) in stream.mmas.iter().enumerate() {
        let (Some(l), Some(r)) = (
            stream.load_index(ctx, mma.get_operand_lhs(ctx)),
            stream.load_index(ctx, mma.get_operand_rhs(ctx)),
        ) else {
            return unsupported("mkt.mma operands must come directly from mkt.load_tile");
        };
        if l == r {
            return unsupported("mkt.mma cannot read one page as both operands");
        }
        let acc = mapped(map, mma.get_operand_accum(ctx))?;
        let start = MmaAsyncOp::new(ctx, pages[l], pages[r], acc)?;
        start.get_operation().insert_at_back(body, ctx);
        pages[l] = start.get_result_out_lhs(ctx);
        pages[r] = start.get_result_out_rhs(ctx);
        (last_reader[l], last_reader[r]) = (Some(m), Some(m));
        in_flight.push((start.get_result_token(ctx), start.get_result_out_accum(ctx)));
    }

    for (ld, page) in stream.loads.iter().zip(&mut pages) {
        let tile = ld.get_result_tile(ctx);
        let read_by_math = tile
            .uses(ctx)
            .iter()
            .any(|u| stream.math.contains(&u.user_op()));
        if read_by_math {
            let new = emit_read(ctx, page, body)?;
            map.map_value(tile, new);
        }
    }
    for &op in &stream.math {
        replay(ctx, op, map, body)?;
    }

    // An MMA's wait frees its accumulator and the pages no later MMA reads.
    for (m, (token, acc)) in in_flight.into_iter().enumerate() {
        let done: Vec<usize> = (0..pages.len())
            .filter(|&i| last_reader[i] == Some(m))
            .collect();
        let carried = done.iter().map(|&i| pages[i]).chain([acc]).collect();
        let wait = WaitOp::new(ctx, token, carried)?;
        wait.get_operation().insert_at_back(body, ctx);
        let results: Vec<Value> = wait.get_operation().deref(ctx).results().collect();
        for (&i, &ready) in done.iter().zip(&results) {
            pages[i] = ready;
        }
        map.map_value(
            stream.mmas[m].get_result_res(ctx),
            *results.last().expect("the accumulator"),
        );
    }
    for (&rx, page) in step_rxs.iter().zip(pages) {
        ChReleaseOp::new(ctx, mapped(map, rx)?, page)?
            .get_operation()
            .insert_at_back(body, ctx);
    }

    let tail = stream
        .op
        .get_body_block(ctx)
        .deref(ctx)
        .get_tail()
        .expect("verified ForOp has yield");
    replay(ctx, tail, map, body)?;
    for i in 0..old_args.len() - 1 {
        let old = stream.op.get_operation().deref(ctx).get_result(i);
        map.map_value(old, c_for.get_operation().deref(ctx).get_result(i));
    }
    Ok(())
}

fn rx_ends(ctx: &Context, channels: &[ChannelOp]) -> Vec<Value> {
    channels.iter().map(|ch| ch.get_result_rx(ctx)).collect()
}

fn emit_storer(
    ctx: &mut Context,
    task: &StageATask,
    channels: &Channels,
    budget: RoleBudget,
) -> Result<()> {
    let mut caps = CapturedArgs::new();
    for st in &task.stores {
        caps.add(st.gbuf(ctx));
        caps.add_all(st.coord_operands(ctx));
    }
    for sig in &task.signals {
        caps.add(sig.event(ctx));
        caps.add_all(sig.coord_operands(ctx));
    }
    let rxs = rx_ends(ctx, &channels.out);
    caps.add_all(rxs.iter().copied());

    let name = ident!("storer");
    let (entry, mut map) = emit_role(ctx, name, RoleKind::Storer, budget, caps, task.end)?;
    for (st, &rx) in task.stores.iter().zip(&rxs) {
        let rx = mapped(&map, rx)?;
        let gbuf = mapped(&map, st.gbuf(ctx))?;
        let coords = st
            .coord_operands(ctx)
            .into_iter()
            .map(|c| mapped(&map, c))
            .collect::<Result<Vec<_>>>()?;
        let offset = st.get_attr_offset(ctx).expect("verified StoreTileOp");

        let pop = ChPopOp::new(ctx, rx)?;
        pop.get_operation().insert_at_back(entry, ctx);
        let store = StoreAsyncOp::new(ctx, pop.get_result_page(ctx), gbuf, coords, offset)?;
        store.get_operation().insert_at_back(entry, ctx);
        let (token, page) = (store.get_result_token(ctx), store.get_result_page(ctx));
        let wait = WaitOp::new(ctx, token, vec![page])?;
        wait.get_operation().insert_at_back(entry, ctx);
        let page = wait.get_operation().deref(ctx).get_result(0);
        ChReleaseOp::new(ctx, rx, page)?
            .get_operation()
            .insert_at_back(entry, ctx);
    }
    for sig in &task.signals {
        replay(ctx, sig.get_operation(), &mut map, entry)?;
    }
    RoleEndOp::new(ctx)
        .get_operation()
        .insert_at_back(entry, ctx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChannelTxType;
    use pliron::{
        parsable::parse_from_str,
        pass::{AnalysisManager, Pass},
        printable::Printable,
        result::ExpectOk,
    };

    const TWO_LAYER: &str = include_str!("../verify/testdata/two_layer.mkt");

    fn parse_mkt_graph(ctx: &mut Context, text: &str) -> GraphOp {
        let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
        Operation::get_op::<GraphOp>(op, ctx).expect("mkt.graph")
    }

    /// Verifies `WarpSpecialize` transforms an unspecialized Stage-A task
    /// family into verified Stage-B roles/channels, round-trips through
    /// print/parse/verify, and is idempotent on a second run.
    #[test]
    fn warp_specialize_specializes_stage_a_roundtrips_and_is_idempotent() {
        let ctx = &mut Context::new();
        let graph = parse_mkt_graph(ctx, TWO_LAYER);
        verify_mkt_graph(ctx, graph).expect_ok(ctx);

        let mut ws = WarpSpecialize::new(WarpSpecConfig::default());
        let mut analyses = AnalysisManager::default();
        let res = ws
            .run(graph.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res.ir_changed, IRStatus::Changed);
        verify_mkt_graph(ctx, graph).expect_ok(ctx);

        let printed = graph.get_operation().disp(ctx).to_string();
        let reparsed = parse_mkt_graph(ctx, &printed);
        verify_mkt_graph(ctx, reparsed).expect_ok(ctx);

        let tasks: Vec<TasksOp> = reparsed
            .get_entry_block(ctx)
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
            .collect();
        assert_eq!(tasks.len(), 2);
        assert!(tasks.iter().all(|&t| is_task_warp_specialized(ctx, t)));

        let res2 = ws
            .run(reparsed.get_operation(), ctx, &mut analyses)
            .expect_ok(ctx);
        assert_eq!(res2.ir_changed, IRStatus::Unchanged);
    }

    #[test]
    fn warp_spec_rejects_zero_config_parameter() {
        let ctx = &mut Context::new();
        let graph = parse_mkt_graph(ctx, TWO_LAYER);
        let bad_cfg = WarpSpecConfig {
            input_channel_depth: 0,
            ..WarpSpecConfig::default()
        };
        let err = warp_specialize_graph(ctx, graph, &bad_cfg).unwrap_err();
        assert!(err.to_string().contains("must be > 0"), "{err}");
    }

    /// Catches rebuilding the consumer from a template when the Stage-A loop yields
    /// its incoming accumulator, i.e. computes zero.
    #[test]
    fn warp_spec_rejects_loop_that_drops_the_product() {
        let ctx = &mut Context::new();
        let text = TWO_LAYER.replace("mkt.yield (next)", "mkt.yield (acc)");
        let graph = parse_mkt_graph(ctx, &text);
        verify_mkt_graph(ctx, graph).expect("safe, just not a matmul");

        let err = warp_specialize_graph(ctx, graph, &WarpSpecConfig::default()).unwrap_err();
        assert!(matches!(
            err.err.downcast_ref::<WarpSpecErr>(),
            Some(WarpSpecErr::UnsupportedTaskShape { .. })
        ));
    }

    /// Lowers the SwiGLU block to Stage B under Hopper's 227 KB of SMEM.
    fn swiglu_stage_b(ctx: &mut Context) -> GraphOp {
        let (graph, _) = dialect_mkg::passes::swiglu_fixture(ctx);
        dialect_mkf::passes::lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        dialect_mkf::passes::fuse_graph(ctx, graph).expect_ok(ctx);
        dialect_mks::passes::schedule_graph(ctx, graph, &Default::default()).expect_ok(ctx);
        let graph = crate::lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
        let config = WarpSpecConfig {
            smem_budget: Some(227 * 1024),
            ..WarpSpecConfig::default()
        };
        warp_specialize_graph(ctx, graph, &config).expect_ok(ctx);
        graph
    }

    /// The whole path for a Task with two MMAs on one page, a sum over that same
    /// page and an input that is loaded once: the result passes T1-T5, also after
    /// a round trip through text, and each Task's channels fit the budget.
    #[test]
    fn swiglu_specializes_within_the_smem_budget() {
        let ctx = &mut Context::new();
        let graph = swiglu_stage_b(ctx);
        let printed = graph.get_operation().disp(ctx).to_string();
        let graph = parse_mkt_graph(ctx, &printed);
        verify_mkt_graph(ctx, graph).expect_ok(ctx);

        let depths: Vec<Vec<u32>> = graph
            .get_entry_block(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
            .map(|task| {
                task.get_body_block(ctx)
                    .iter(ctx)
                    .filter_map(|op| Operation::get_op::<ChannelOp>(op, ctx))
                    .map(|ch| {
                        ChannelTxType::of_value(ctx, ch.get_result_tx(ctx))
                            .unwrap()
                            .depth()
                    })
                    .collect()
            })
            .collect();
        // Three 16 KB pages per step only fit three deep next to 64 KB of output.
        assert_eq!(depths, [vec![3, 3, 3, 2], vec![4, 4, 1, 2]]);
    }
}
