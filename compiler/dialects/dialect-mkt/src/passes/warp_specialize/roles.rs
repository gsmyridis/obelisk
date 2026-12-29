//! Writes the loader, consumer and storer of one Task.
//!
//! With one input per step and one per Task, the three roles look like this:
//!
//! ```text
//! loader                     consumer                         storer
//! event_wait; read_index     acc = tile_zero                  p = ch_pop out
//! for {                      for {                            store_async p; wait
//!   p = ch_acquire step        a = ch_pop step                ch_release p
//!   load_async p               mma_async a, ..., acc          event_signal
//!   ch_push_async p            tile math
//! }                            wait; ch_release a
//! p = ch_acquire once        }
//! load_async p               s = ch_pop once; read_page s
//! ch_push_async p            tile math
//!                            q = ch_acquire out
//!                            write_page q; ch_push q
//!                            ch_release s
//! ```

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::{
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::IRRewriter,
    },
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{TaskChannels, stage_a::StageATask, unsupported};
use crate::{
    attributes::{RoleBudget, RoleConfigAttr, RoleKind},
    ops::{
        ChannelAcquireOp, ChannelOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp,
        ChannelReleaseOp, ForOp, LoadAsyncOp, LoadTileOp, MmaAsyncOp, ReadPageOp, RoleEndOp,
        RoleOp, StoreAsyncOp, WaitOp, WritePageOp, YieldOp,
    },
    passes::without_repeats,
};

// =======================================================================
// RoleBuilder
// =======================================================================

/// Builds the body of one role.
struct RoleBuilder {
    entry: Ptr<BasicBlock>,
    /// From each value of the Stage A body to the value that stands for it in this role.
    map: IrMapping,
}

impl RoleBuilder {
    /// Adds an empty role before `end`. It receives `operands`, each of them once.
    fn new(
        ctx: &mut Context,
        kind: RoleKind,
        budget: RoleBudget,
        operands: Vec<Value>,
        end: Ptr<Operation>,
    ) -> Result<Self> {
        let name = Identifier::try_from(kind.keyword()).expect("valid identifier");
        let operands = without_repeats(operands);
        let role = RoleOp::new(
            ctx,
            name,
            RoleConfigAttr::new(kind, budget),
            operands.clone(),
        )?;
        role.get_operation().insert_before(ctx, end);
        let entry = role.get_entry_block(ctx);
        let mut map = IrMapping::new();
        for (outer, arg) in operands.into_iter().zip(entry.deref(ctx).arguments()) {
            map.map_value(outer, arg);
        }
        Ok(Self { entry, map })
    }

    /// The value that stands for `outer` in this role.
    fn get(&self, outer: Value) -> Result<Value> {
        match self.map.lookup_value(outer) {
            Some(value) => Ok(value),
            None => unsupported("a role reads a value that no channel carries to it"),
        }
    }

    fn get_all(&self, outer: Vec<Value>) -> Result<Vec<Value>> {
        outer.into_iter().map(|value| self.get(value)).collect()
    }

    /// Copies `op` to the end of `block`, with the operands that stand for its own in this role.
    fn copy(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        op: Ptr<Operation>,
    ) -> Result<()> {
        self.get_all(op.deref(ctx).operands().collect())?;
        let mut rewriter = IRRewriter::<DummyListener>::default();
        clone_operation(op, ctx, &mut rewriter, &mut self.map).insert_at_back(block, ctx);
        Ok(())
    }

    /// Ends the role.
    fn finish(self, ctx: &mut Context) {
        let end = RoleEndOp::new(ctx);
        end.get_operation().insert_at_back(self.entry, ctx);
    }
}

fn tx_ends(ctx: &Context, channels: &[ChannelOp]) -> Vec<Value> {
    channels.iter().map(|ch| ch.get_result_tx(ctx)).collect()
}

fn rx_ends(ctx: &Context, channels: &[ChannelOp]) -> Vec<Value> {
    channels.iter().map(|ch| ch.get_result_rx(ctx)).collect()
}

// =======================================================================
// Loader
// =======================================================================

/// Adds the role that waits for Events and loads pages.
pub(super) fn emit_loader(
    ctx: &mut Context,
    task: &StageATask,
    channels: &TaskChannels,
    budget: RoleBudget,
) -> Result<()> {
    let old_step = task.stream.op.step_coord(ctx);
    let (step_txs, once_txs) = (tx_ends(ctx, &channels.step), tx_ends(ctx, &channels.once));
    let mut operands = Vec::new();
    for wait in task.waits.iter().chain(&task.stream.waits) {
        operands.push(wait.event(ctx));
        operands.extend(wait.coord_operands(ctx));
    }
    for read in &task.reads {
        operands.push(read.buffer(ctx));
        operands.extend(read.coord_operands(ctx));
    }
    for load in task.loads.iter().chain(&task.stream.loads) {
        operands.push(load.buffer(ctx));
        operands.extend(load.coord_operands(ctx));
    }
    operands.extend(step_txs.iter().chain(&once_txs));
    // The role has a loop of its own, and reads positions itself.
    let reads: Vec<Value> = task.reads.iter().map(|r| r.get_result_index(ctx)).collect();
    operands.retain(|operand| *operand != old_step && !reads.contains(operand));
    let mut role = RoleBuilder::new(ctx, RoleKind::Loader, budget, operands, task.end)?;
    let entry = role.entry;

    for wait in &task.waits {
        role.copy(ctx, entry, wait.get_operation())?;
    }
    for read in &task.reads {
        role.copy(ctx, entry, read.get_operation())?;
    }
    let bound = task.stream.bound(ctx);
    let for_op = ForOp::new(ctx, bound, vec![])?;
    for_op.get_operation().insert_at_back(entry, ctx);
    let body = for_op.get_body_block(ctx);
    role.map.map_value(old_step, for_op.step_coord(ctx));
    for wait in &task.stream.waits {
        role.copy(ctx, body, wait.get_operation())?;
    }
    for (load, &tx) in task.stream.loads.iter().zip(&step_txs) {
        emit_load(ctx, &role, body, load, tx)?;
    }
    let end = YieldOp::new(ctx, vec![]);
    end.get_operation().insert_at_back(body, ctx);

    // The once-per-Task transfers start last. If a target lets the loader run ahead into the next
    // Task, their single page is still in use by the epilogue of this one, and a loader that
    // waited for it first would leave the stream channels empty meanwhile. The consumer has all
    // steps that are still in those channels to do before it needs these pages, which hides their
    // latency.
    for (load, &tx) in task.loads.iter().zip(&once_txs) {
        emit_load(ctx, &role, entry, load, tx)?;
    }
    role.finish(ctx);
    Ok(())
}

/// Adds `ch_acquire`, `load_async` and `ch_push_async` to `block`. The page goes to the consumer
/// while the transfer is still running.
fn emit_load(
    ctx: &mut Context,
    role: &RoleBuilder,
    block: Ptr<BasicBlock>,
    load: &LoadTileOp,
    tx: Value,
) -> Result<()> {
    let tx = role.get(tx)?;
    let buffer = role.get(load.buffer(ctx))?;
    let coords = role.get_all(load.coord_operands(ctx))?;
    let offset = load.get_attr_offset(ctx).expect("verified LoadTileOp");

    let acquire = ChannelAcquireOp::new(ctx, tx)?;
    acquire.get_operation().insert_at_back(block, ctx);
    let page = acquire.get_result_page(ctx);
    let start = LoadAsyncOp::new(ctx, buffer, page, coords, offset)?;
    start.get_operation().insert_at_back(block, ctx);
    let (page, token) = (start.get_result_page(ctx), start.get_result_token(ctx));
    let push = ChannelPushAsyncOp::new(ctx, tx, page, token)?;
    push.get_operation().insert_at_back(block, ctx);
    Ok(())
}

// =======================================================================
// Consumer
// =======================================================================

/// Adds the role that computes.
pub(super) fn emit_consumer(
    ctx: &mut Context,
    task: &StageATask,
    channels: &TaskChannels,
    budget: RoleBudget,
) -> Result<()> {
    let (step_rxs, once_rxs) = (rx_ends(ctx, &channels.step), rx_ends(ctx, &channels.once));
    let out_txs = tx_ends(ctx, &channels.out);
    let operands = [&step_rxs[..], &once_rxs, &out_txs].concat();
    let mut role = RoleBuilder::new(ctx, RoleKind::Consumer, budget, operands, task.end)?;
    let entry = role.entry;

    for zero in &task.zeros {
        role.copy(ctx, entry, zero.get_operation())?;
    }
    emit_consumer_loop(ctx, &mut role, task, &step_rxs)?;

    // A once-per-Task page is held until the outputs are written, so that a target can read it
    // from SMEM instead of copying it to registers.
    let mut once_pages = Vec::with_capacity(once_rxs.len());
    for (load, &rx) in task.loads.iter().zip(&once_rxs) {
        let rx = role.get(rx)?;
        let pop = ChannelPopOp::new(ctx, rx)?;
        pop.get_operation().insert_at_back(entry, ctx);
        let (page, tile) = emit_read(ctx, entry, pop.get_result_page(ctx))?;
        role.map.map_value(load.get_result_tile(ctx), tile);
        once_pages.push((rx, page));
    }
    for &op in &task.math {
        role.copy(ctx, entry, op)?;
    }
    for (store, &tx) in task.stores.iter().zip(&out_txs) {
        let (tx, tile) = (role.get(tx)?, role.get(store.tile(ctx))?);
        let acquire = ChannelAcquireOp::new(ctx, tx)?;
        acquire.get_operation().insert_at_back(entry, ctx);
        let write = WritePageOp::new(ctx, tile, acquire.get_result_page(ctx))?;
        write.get_operation().insert_at_back(entry, ctx);
        let push = ChannelPushOp::new(ctx, tx, write.get_result_out_page(ctx))?;
        push.get_operation().insert_at_back(entry, ctx);
    }
    for (rx, page) in once_pages {
        let release = ChannelReleaseOp::new(ctx, rx, page)?;
        release.get_operation().insert_at_back(entry, ctx);
    }
    role.finish(ctx);
    Ok(())
}

/// Adds the stream loop. One step pops every page, starts every MMA, does the other tile math
/// while they run, and then waits for them and releases the pages.
///
/// An MMA whose left operand is computed in this step, such as a tile times the gains of a norm,
/// has no page to start on. It stays a `mkt.mma` of tiles, after the math it depends on.
fn emit_consumer_loop(
    ctx: &mut Context,
    role: &mut RoleBuilder,
    task: &StageATask,
    step_rxs: &[Value],
) -> Result<()> {
    let stream = &task.stream;
    let old_body = stream.op.get_body_block(ctx);
    let first_accs = role.get_all(stream.op.get_operation().deref(ctx).operands().collect())?;
    let bound = stream.bound(ctx);
    let for_op = ForOp::new(ctx, bound, first_accs)?;
    for_op.get_operation().insert_at_back(role.entry, ctx);
    let body = for_op.get_body_block(ctx);
    for (old, new) in old_body
        .deref(ctx)
        .arguments()
        .zip(body.deref(ctx).arguments())
    {
        role.map.map_value(old, new);
    }

    let mut pages = Vec::with_capacity(step_rxs.len());
    for &rx in step_rxs {
        let pop = ChannelPopOp::new(ctx, role.get(rx)?)?;
        pop.get_operation().insert_at_back(body, ctx);
        pages.push(pop.get_result_page(ctx));
    }

    // Start the MMAs. A page that several of them read passes through each one.
    let mut last_reader = vec![None; pages.len()];
    let mut in_flight = Vec::with_capacity(stream.mmas.len());
    let mut of_tiles = Vec::new();
    for mma in &stream.mmas {
        let Some(rhs) = stream.load_index(ctx, mma.get_operand_rhs(ctx)) else {
            return unsupported(
                "the right operand of mkt.mma must come directly from mkt.load_tile",
            );
        };
        let Some(lhs) = stream.load_index(ctx, mma.get_operand_lhs(ctx)) else {
            of_tiles.push(mma.get_operation());
            continue;
        };
        if lhs == rhs {
            return unsupported("mkt.mma cannot read one page as both operands");
        }
        let acc = role.get(mma.get_operand_accum(ctx))?;
        let start = MmaAsyncOp::new(ctx, pages[lhs], pages[rhs], acc)?;
        start.get_operation().insert_at_back(body, ctx);
        pages[lhs] = start.get_result_out_lhs(ctx);
        pages[rhs] = start.get_result_out_rhs(ctx);
        let index = in_flight.len();
        (last_reader[lhs], last_reader[rhs]) = (Some(index), Some(index));
        let (token, acc) = (start.get_result_token(ctx), start.get_result_out_accum(ctx));
        in_flight.push((mma, token, acc));
    }

    for (load, page) in stream.loads.iter().zip(&mut pages) {
        let old_tile = load.get_result_tile(ctx);
        let uses = old_tile.uses(ctx);
        let is_read = |op| stream.math.contains(&op) || of_tiles.contains(&op);
        if uses.iter().any(|u| is_read(u.user_op())) {
            let (new_page, tile) = emit_read(ctx, body, *page)?;
            *page = new_page;
            role.map.map_value(old_tile, tile);
        }
    }
    for &op in stream.math.iter().chain(&of_tiles) {
        role.copy(ctx, body, op)?;
    }

    // The wait for an MMA returns its accumulator and the pages that no later MMA reads.
    for (index, (mma, token, acc)) in in_flight.into_iter().enumerate() {
        let done: Vec<usize> = (0..pages.len())
            .filter(|&page| last_reader[page] == Some(index))
            .collect();
        let carried = done.iter().map(|&page| pages[page]).chain([acc]).collect();
        let wait = WaitOp::new(ctx, token, carried)?;
        wait.get_operation().insert_at_back(body, ctx);
        let wait_op = wait.get_operation().deref(ctx);
        for (page, ready) in done.iter().zip(wait_op.results()) {
            pages[*page] = ready;
        }
        let acc = wait_op.get_result(done.len());
        role.map.map_value(mma.get_result_res(ctx), acc);
    }
    for (&rx, page) in step_rxs.iter().zip(pages) {
        let release = ChannelReleaseOp::new(ctx, role.get(rx)?, page)?;
        release.get_operation().insert_at_back(body, ctx);
    }

    let end = old_body.deref(ctx).get_tail();
    role.copy(ctx, body, end.expect("verified ForOp has yield"))?;
    let old_op = stream.op.get_operation().deref(ctx);
    for (old, new) in old_op
        .results()
        .zip(for_op.get_operation().deref(ctx).results())
    {
        role.map.map_value(old, new);
    }
    Ok(())
}

/// Adds a read of `page` as a tile to `block`. Returns the page under its new name, and the tile.
fn emit_read(ctx: &mut Context, block: Ptr<BasicBlock>, page: Value) -> Result<(Value, Value)> {
    let read = ReadPageOp::new(ctx, page)?;
    read.get_operation().insert_at_back(block, ctx);
    Ok((read.get_result_out_page(ctx), read.get_result_tile(ctx)))
}

// =======================================================================
// Storer
// =======================================================================

/// Adds the role that stores the outputs and signals Events.
pub(super) fn emit_storer(
    ctx: &mut Context,
    task: &StageATask,
    channels: &TaskChannels,
    budget: RoleBudget,
) -> Result<()> {
    let rxs = rx_ends(ctx, &channels.out);
    let mut operands = Vec::new();
    for store in &task.stores {
        operands.push(store.buffer(ctx));
        operands.extend(store.coord_operands(ctx));
    }
    for signal in &task.signals {
        operands.push(signal.event(ctx));
        operands.extend(signal.coord_operands(ctx));
    }
    operands.extend(&rxs);
    let mut role = RoleBuilder::new(ctx, RoleKind::Storer, budget, operands, task.end)?;
    let entry = role.entry;

    for (store, &rx) in task.stores.iter().zip(&rxs) {
        let rx = role.get(rx)?;
        let buffer = role.get(store.buffer(ctx))?;
        let coords = role.get_all(store.coord_operands(ctx))?;
        let offset = store.get_attr_offset(ctx).expect("verified StoreTileOp");

        let pop = ChannelPopOp::new(ctx, rx)?;
        pop.get_operation().insert_at_back(entry, ctx);
        let start = StoreAsyncOp::new(ctx, pop.get_result_page(ctx), buffer, coords, offset)?;
        start.get_operation().insert_at_back(entry, ctx);
        let (page, token) = (start.get_result_page(ctx), start.get_result_token(ctx));
        let wait = WaitOp::new(ctx, token, vec![page])?;
        wait.get_operation().insert_at_back(entry, ctx);
        let page = wait.get_operation().deref(ctx).get_result(0);
        let release = ChannelReleaseOp::new(ctx, rx, page)?;
        release.get_operation().insert_at_back(entry, ctx);
    }
    for signal in &task.signals {
        role.copy(ctx, entry, signal.get_operation())?;
    }
    role.finish(ctx);
    Ok(())
}
