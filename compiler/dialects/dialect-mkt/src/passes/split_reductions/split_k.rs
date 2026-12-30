//! Split-K: the parts of a matrix product Task each run some of its stream steps.

use std::collections::HashMap;

use common::{
    DType, Device, Dim, TypeExt,
    ir::{AppendTo, producer},
};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    irbuild::cloning::IrMapping,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{Typed, TypedHandle},
    value::Value,
};

use super::{
    NewTasks, SplitConfig, add_buffer, add_part_events, grid_2d, signal_part, values_used,
    wait_for_parts,
};
use crate::{
    attributes::{BoundExpr, DimTileOffset, RoleKind, TileOffsetAttr, TripCountAttr},
    ops::{
        ChannelAcquireOp, ChannelOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp,
        ChannelReleaseOp, EventSignalOp, EventWaitOp, ForOp, LoadAsyncOp, LoadTileOp, PartStepOp,
        ReadPageOp, RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, TasksOp, TileAddOp, TileZeroOp,
        TransferOp, WaitOp, WritePageOp, YieldOp, is_tile_math,
    },
    passes::{copy, new_role},
    types::{HbmBufferType, PageType, TileType},
    verify::is_task_warp_specialized,
};

/// Splits `tasks` if it is a Stage-B matrix product and there are SMs to share its Tasks. Returns
/// whether it did. `tasks` itself stays where it is.
pub(super) fn split(ctx: &mut Context, tasks: TasksOp, config: &SplitConfig) -> Result<bool> {
    let Some(whole) = WholeTask::parse(ctx, tasks) else {
        return Ok(false);
    };
    if whole.result.tile[0] < config.min_split_k_rows.into() {
        return Ok(false);
    }
    let sms_per_task = config.sms_per_task(&whole.grid).unwrap_or(1);
    let most = sms_per_task.min(config.max_split_k.into());
    let Some(parts) = num_parts(ctx, &whole, most) else {
        return Ok(false);
    };

    let partials = Partials::new(ctx, tasks, &whole, parts)?;
    let events = add_part_events(ctx, tasks, &whole.grid, parts)?;
    emit_parts(ctx, tasks, &whole, &partials, events, parts)?;
    emit_merge(ctx, tasks, &whole, &partials, events, parts)?;
    Ok(true)
}

/// Into how many parts to divide the steps of `whole`, with at most `most`, or `None` if it stays whole.
///
/// The slowest part decides when the merge starts, so its steps are as few as `most` allows, and there
/// are no more parts than that takes. All parts have equally many. If the steps cannot be divided like
/// that, the last parts go beyond the end of the operands, where a load gives zeros. A Task that waits
/// in its steps may not do that, because no Event stands for what lies there.
///
/// One step alone would not be worth it: a part could not load the next page while it multiplies the
/// current one.
fn num_parts(ctx: &Context, whole: &WholeTask, most: i64) -> Option<i64> {
    let num_steps = whole.num_steps;
    if whole.waits_in_steps(ctx) {
        let divides = |parts: &i64| num_steps % parts == 0 && num_steps / parts >= 2;
        return (2..=most).rev().find(divides);
    }
    if most < 2 {
        return None;
    }
    let steps_per_part = ((num_steps as u64).div_ceil(most as u64) as i64).max(2);
    let parts = (num_steps as u64).div_ceil(steps_per_part as u64) as i64;
    (parts > 1).then_some(parts)
}

// =======================================================================
// WholeTask
// =======================================================================

/// The roles of a Task, taken apart into what the parts do and what is left for the merge.
///
/// Values and ops are those of the old roles.
struct WholeTask {
    grid: [BoundExpr; 2],
    num_steps: i64,
    /// From each block argument of a role to what the role gets for it: a block argument of the
    /// Tasks, or an end of a channel.
    outer: HashMap<Value, Value>,

    loader: RoleOp,
    /// The waits before the stream loop.
    waits: Vec<Ptr<Operation>>,
    /// The loads outside of the stream loop, by channel.
    once: HashMap<Ptr<Operation>, LoadAsyncOp>,
    loader_loop: ForOp,

    consumer: RoleOp,
    zeros: Vec<Ptr<Operation>>,
    consumer_loop: ForOp,
    epilogue: Vec<Ptr<Operation>>,

    store: StoreAsyncOp,
    signals: Vec<Ptr<Operation>>,
    result: ResultTile,
}

/// The result of all Tasks, and the tile that each one stores.
struct ResultTile {
    size: [Dim; 2],
    device: Device,
    tile: [i64; 2],
}

impl WholeTask {
    /// Takes `tasks` apart, or returns `None` if it is not a matrix product with static sizes whose
    /// epilogue writes the tile `[c0 * bm, c1 * bn]` of a 2D buffer and reads the same tile of others,
    /// or the tile `[c1 * bn]` of 1D buffers.
    fn parse(ctx: &Context, tasks: TasksOp) -> Option<Self> {
        if !is_task_warp_specialized(ctx, tasks) {
            return None;
        }
        let grid = grid_2d(ctx, tasks)?;
        let body = tasks.get_body_block(ctx).deref(ctx);
        let coords: Vec<Value> = body.arguments().take(2).collect();
        let roles: Vec<RoleOp> = body
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<RoleOp>(op, ctx))
            .collect();
        let role = |kind| {
            let is_kind = |role: &&RoleOp| role.config(ctx).kind() == kind;
            let mut of_kind = roles.iter().filter(is_kind);
            of_kind.next().copied().filter(|_| of_kind.next().is_none())
        };
        let (loader, consumer) = (role(RoleKind::Loader)?, role(RoleKind::Consumer)?);
        let storer = role(RoleKind::Storer)?;
        if roles.len() != 3 {
            return None;
        }
        let mut outer = HashMap::new();
        for role in &roles {
            let entry = role.get_entry_block(ctx).deref(ctx);
            let operands = role.get_operation().deref(ctx);
            outer.extend(entry.arguments().zip(operands.operands()));
        }

        let (before_loop, loader_loop, after_loop) = around_loop(ctx, loader)?;
        // A part waits before its steps, so a wait after them would be lost.
        let is_wait = |op: &Ptr<Operation>| Operation::is_op::<EventWaitOp>(*op, ctx);
        if after_loop.iter().any(is_wait) {
            return None;
        }
        let mut waits = Vec::new();
        let mut once = HashMap::new();
        for op in before_loop.into_iter().chain(after_loop) {
            if Operation::is_op::<EventWaitOp>(op, ctx) {
                waits.push(op);
            } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
                let acquire = producer::<ChannelAcquireOp>(ctx, load.page(ctx))?;
                let channel = outer.get(&acquire.get_operand_tx(ctx))?.defining_op()?;
                once.insert(channel, load);
            } else if !(Operation::is_op::<ChannelAcquireOp>(op, ctx)
                || Operation::is_op::<ChannelPushAsyncOp>(op, ctx)
                || Operation::is_op::<RoleEndOp>(op, ctx))
            {
                return None;
            }
        }

        let (zeros, consumer_loop, epilogue) = around_loop(ctx, consumer)?;
        let is_zero = |op: &Ptr<Operation>| Operation::is_op::<TileZeroOp>(*op, ctx);
        if !zeros.iter().all(is_zero) {
            return None;
        }
        let BoundExpr::Static(num_steps) = loader_loop.bound(ctx) else {
            return None;
        };
        if consumer_loop.bound(ctx) != BoundExpr::Static(num_steps) {
            return None;
        }

        let (mut stores, mut signals) = (Vec::new(), Vec::new());
        for op in storer.get_entry_block(ctx).deref(ctx).iter(ctx) {
            if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
                stores.push(store);
            } else if Operation::is_op::<EventSignalOp>(op, ctx) {
                signals.push(op);
            } else if !(Operation::is_op::<ChannelPopOp>(op, ctx)
                || Operation::is_op::<WaitOp>(op, ctx)
                || Operation::is_op::<ChannelReleaseOp>(op, ctx)
                || Operation::is_op::<RoleEndOp>(op, ctx))
            {
                return None;
            }
        }
        let [store] = stores[..] else {
            return None;
        };
        let page = PageType::of_value(ctx, store.page(ctx)).ok()?;
        let &[bm, bn] = page.shape() else {
            return None;
        };
        // The merge has no TMA to fill what lies outside of a buffer, and none of it matters if
        // every tile of the epilogue is the same part of a buffer as the tile of the result, or as
        // its columns.
        let place = |transfer: &dyn TransferOp| {
            let (coord_operands, offset) = (transfer.coord_operands(ctx), transfer.offset(ctx));
            let at = |arg_idx: usize| outer.get(&coord_operands[arg_idx]).copied();
            let entries = offset.entries().iter().map(|entry| match *entry {
                DimTileOffset::Scaled { arg_idx, stride } => Some((at(arg_idx)?, stride)),
                _ => None,
            });
            entries.collect::<Vec<_>>()
        };
        let result_tile = [Some((coords[0], bm)), Some((coords[1], bn))];
        let loads_result_tile = |load: &LoadAsyncOp| {
            let place = place(load);
            place == result_tile || place == result_tile[1..]
        };
        if place(&store) != result_tile || !once.values().all(loads_result_tile) {
            return None;
        }
        let buffer = HbmBufferType::of_value(ctx, store.buffer(ctx)).ok()?;
        let [rows @ Dim::Static(_), cols @ Dim::Static(_)] = buffer.shape() else {
            return None;
        };
        let result = ResultTile {
            size: [rows.clone(), cols.clone()],
            device: buffer.device(),
            tile: [bm, bn],
        };

        let whole = Self {
            grid,
            num_steps,
            outer,
            loader,
            waits,
            once,
            loader_loop,
            consumer,
            zeros,
            consumer_loop,
            epilogue,
            store,
            signals,
            result,
        };
        whole.epilogue_is_mergeable(ctx).then_some(whole)
    }

    /// Whether [`emit_epilogue`] knows every op of the epilogue, and the epilogue reads only pages
    /// that are loaded once per Task.
    fn epilogue_is_mergeable(&self, ctx: &Context) -> bool {
        let mut num_writes = 0;
        for &op in &self.epilogue {
            if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx) {
                if !self
                    .once
                    .contains_key(&self.channel(ctx, pop.get_operand_rx(ctx)))
                {
                    return false;
                }
            } else if Operation::is_op::<WritePageOp>(op, ctx) {
                num_writes += 1;
            } else if !(is_tile_math(ctx, op)
                || Operation::is_op::<TileZeroOp>(op, ctx)
                || Operation::is_op::<ReadPageOp>(op, ctx)
                || Operation::is_op::<ChannelAcquireOp>(op, ctx)
                || Operation::is_op::<ChannelPushOp>(op, ctx)
                || Operation::is_op::<ChannelReleaseOp>(op, ctx)
                || Operation::is_op::<RoleEndOp>(op, ctx))
            {
                return false;
            }
        }
        num_writes == 1
    }

    /// Whether the loader waits for Events in its stream loop, so that a step may have one of its own.
    fn waits_in_steps(&self, ctx: &Context) -> bool {
        let body = self.loader_loop.get_body_block(ctx).deref(ctx);
        body.iter(ctx)
            .any(|op| Operation::is_op::<EventWaitOp>(op, ctx))
    }

    /// The `mkt.channel` that `endpoint`, a block argument of a role, belongs to.
    fn channel(&self, ctx: &Context, endpoint: Value) -> Ptr<Operation> {
        let channel = self.outer[&endpoint].defining_op();
        let channel = channel.filter(|&op| Operation::is_op::<ChannelOp>(op, ctx));
        channel.expect("a verified role gets the ends of its channels from mkt.channel")
    }

    /// The block arguments of the Tasks that `ops` use, which are inside of a role.
    fn task_values_used(&self, ctx: &Context, ops: &[Ptr<Operation>]) -> Vec<Value> {
        let used = values_used(ctx, ops);
        let outer = used.iter().filter_map(|value| self.outer.get(value));
        outer.copied().collect()
    }

    /// Lets `map`, which knows the values of the Tasks, also know the block arguments of the roles.
    fn see_through_roles(&self, map: &mut IrMapping) {
        for (&arg, &outer) in &self.outer {
            if let Some(new) = map.lookup_value(outer) {
                map.map_value(arg, new);
            }
        }
    }
}

/// The ops of `role` before its only loop, the loop, and the ops after it.
#[allow(clippy::type_complexity)]
fn around_loop(
    ctx: &Context,
    role: RoleOp,
) -> Option<(Vec<Ptr<Operation>>, ForOp, Vec<Ptr<Operation>>)> {
    let ops: Vec<Ptr<Operation>> = role.get_entry_block(ctx).deref(ctx).iter(ctx).collect();
    let is_loop = |op: &Ptr<Operation>| Operation::is_op::<ForOp>(*op, ctx);
    let at = ops.iter().position(is_loop)?;
    let (before, after) = (&ops[..at], &ops[at + 1..]);
    if after.iter().any(is_loop) {
        return None;
    }
    let for_op = Operation::get_op::<ForOp>(ops[at], ctx)?;
    Some((before.to_vec(), for_op, after.to_vec()))
}

// =======================================================================
// Partial Results
// =======================================================================

/// The buffers through which the parts hand their accumulators to the merge.
struct Partials {
    /// One per value that the stream loop carries.
    buffers: Vec<Partial>,
}

struct Partial {
    buffer: Value,
    /// Where the tile of a part is. The coordinates are the part, then those of the Task.
    offset: TileOffsetAttr,
}

impl Partials {
    /// Adds the buffers before `tasks`.
    ///
    /// The products of a part have the layout of the result: `[parts, rows, cols]`. For any other
    /// accumulator, such as a sum per row, each Task has its own: `[parts, M, N, ..tile]`.
    fn new(ctx: &mut Context, tasks: TasksOp, whole: &WholeTask, parts: i64) -> Result<Self> {
        let accums: Vec<(Vec<i64>, DType)> = {
            let for_op = whole.consumer_loop.get_operation().deref(ctx);
            let types = for_op.results().map(|accum| {
                let tile = TileType::of_value(ctx, accum)?;
                Ok((tile.shape().to_vec(), tile.dtype()))
            });
            types.collect::<Result<_>>()?
        };
        let ResultTile { size, device, tile } = &whole.result;
        let num_tiles = whole.grid.iter().map(|bound| match bound {
            BoundExpr::Static(n) => Dim::Static(*n),
            BoundExpr::CeilDiv { .. } => unreachable!("only a static grid is split"),
        });
        let num_tiles: Vec<Dim> = num_tiles.collect();

        let mut buffers = Vec::with_capacity(accums.len());
        for (accum, dtype) in accums {
            let index = |arg_idx| DimTileOffset::Index { arg_idx };
            let (dims, offset) = if accum == tile {
                let scaled = |arg_idx, stride| DimTileOffset::Scaled { arg_idx, stride };
                let offset = vec![index(0), scaled(1, tile[0]), scaled(2, tile[1])];
                (size.to_vec(), offset)
            } else {
                let elems = accum.iter().map(|&n| Dim::Static(n));
                let mut offset = vec![index(0), index(1), index(2)];
                offset.extend(accum.iter().map(|_| DimTileOffset::All));
                (num_tiles.iter().cloned().chain(elems).collect(), offset)
            };
            let shape = [&[Dim::Static(parts)], &dims[..]].concat();
            buffers.push(Partial {
                buffer: add_buffer(ctx, tasks, shape, dtype, *device),
                offset: TileOffsetAttr::new(offset),
            });
        }
        Ok(Self { buffers })
    }

    /// The buffers, followed by the Events of the parts.
    fn with_events(&self, events: Value) -> Vec<Value> {
        let buffers = self.buffers.iter().map(|partial| partial.buffer);
        buffers.chain([events]).collect()
    }
}

// =======================================================================
// Parts
// =======================================================================

fn emit_parts(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partials: &Partials,
    events: Value,
    parts: i64,
) -> Result<()> {
    let loader_loop = whole.loader_loop.get_operation();
    let loader_ops = [&whole.waits[..], &[loader_loop]].concat();
    let consumer_ops = [&whole.zeros[..], &[whole.consumer_loop.get_operation()]].concat();
    let kept = whole.task_values_used(ctx, &loader_ops);
    let grid = [&whole.grid[..], &[BoundExpr::Static(parts)]].concat();
    let added = partials.with_events(events);
    let mut new = NewTasks::new(ctx, tasks, "parts", grid, &kept, &added)?;

    let channels: Vec<Ptr<Operation>> = tasks
        .get_body_block(ctx)
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<ChannelOp>(op, ctx))
        .filter(|channel| kept.contains(&channel.get_result_tx(ctx)))
        .map(|channel| channel.get_operation())
        .collect();
    for channel in channels {
        copy(ctx, new.body, channel, &mut new.map);
    }
    let steps_per_part = (whole.num_steps as u64).div_ceil(parts as u64) as i64;

    let part = new.coords[2];
    let (entry, mut map) = add_role(ctx, whole, whole.loader, &loader_ops, &[part], &new)?;
    for &op in &loader_ops {
        copy(ctx, entry, op, &mut map);
    }
    let for_op = copied_loop(ctx, whole.loader_loop, &map);
    for_op.set_attr_bound(ctx, TripCountAttr::new(BoundExpr::Static(steps_per_part)));
    let step = for_op.step_coord(ctx);
    let old_uses = step.uses(ctx);
    let part = map.lookup_value_or_default(part);
    let whole_step = PartStepOp::new(ctx, part, step, steps_per_part)?;
    let body = for_op.get_body_block(ctx);
    whole_step.get_operation().insert_at_front(body, ctx);
    for old_use in old_uses {
        step.replace_use_with(ctx, old_use, &whole_step.get_result_whole_step(ctx));
    }
    RoleEndOp::new(ctx).append_to(ctx, entry);

    let added = [&new.coords[..], &new.added].concat();
    let (entry, mut map) = add_role(ctx, whole, whole.consumer, &consumer_ops, &added, &new)?;
    for &op in &consumer_ops {
        copy(ctx, entry, op, &mut map);
    }
    let for_op = copied_loop(ctx, whole.consumer_loop, &map);
    for_op.set_attr_bound(ctx, TripCountAttr::new(BoundExpr::Static(steps_per_part)));
    let accums: Vec<Value> = for_op.get_operation().deref(ctx).results().collect();
    let added: Vec<Value> = added
        .into_iter()
        .map(|value| map.lookup_value_or_default(value))
        .collect();
    let [row, col, part, ref buffers @ .., events] = added[..] else {
        unreachable!("the grid of the parts is 3D, and the Events come last");
    };
    for ((accum, partial), &buffer) in accums.into_iter().zip(&partials.buffers).zip(buffers) {
        let coords = vec![part, row, col];
        StoreTileOp::new(ctx, accum, buffer, coords, partial.offset.clone())?.append_to(ctx, entry);
    }
    signal_part(ctx, entry, events, [row, col])?;
    RoleEndOp::new(ctx).append_to(ctx, entry);

    new.finish(ctx, tasks);
    Ok(())
}

/// Adds a role like `old` to `new`, for those of its ops that are in `ops`. It also gets `added`,
/// values of `new`. Returns its body, and what stands there for the values of `old` and for `added`.
fn add_role(
    ctx: &mut Context,
    whole: &WholeTask,
    old: RoleOp,
    ops: &[Ptr<Operation>],
    added: &[Value],
    new: &NewTasks,
) -> Result<(Ptr<BasicBlock>, IrMapping)> {
    let kept: Vec<(Value, Value)> = values_used(ctx, ops)
        .into_iter()
        .filter_map(|arg| Some((arg, *whole.outer.get(&arg)?)))
        .map(|(arg, outer)| (arg, new.map.lookup_value(outer)))
        .map(|(arg, outer)| (arg, outer.expect("the new Tasks get what their ops use")))
        .collect();
    let operands = kept.iter().map(|&(_, outer)| outer);
    let operands = operands.chain(added.iter().copied()).collect();
    let (name, config) = (old.get_symbol_name(ctx), old.config(ctx));
    let (role, mut map) = new_role(ctx, name, config, operands)?;
    role.append_to(ctx, new.body);
    for (old_arg, outer) in kept {
        map.map_value(old_arg, map.lookup_value_or_default(outer));
    }
    Ok((role.get_entry_block(ctx), map))
}

fn copied_loop(ctx: &Context, old: ForOp, map: &IrMapping) -> ForOp {
    let copied = map.lookup_op(old.get_operation());
    copied
        .and_then(|op| Operation::get_op::<ForOp>(op, ctx))
        .expect("the loop was copied, and a copy is of the same kind")
}

// =======================================================================
// Merge
// =======================================================================

fn emit_merge(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partials: &Partials,
    events: Value,
    parts: i64,
) -> Result<()> {
    let loads = whole.once.values().map(|load| load.get_operation());
    let mut ops: Vec<Ptr<Operation>> = loads.chain(whole.waits.iter().copied()).collect();
    ops.push(whole.store.get_operation());
    ops.extend(&whole.signals);
    let kept = whole.task_values_used(ctx, &ops);
    let added = partials.with_events(events);
    let mut new = NewTasks::new(ctx, tasks, "merge", whole.grid.to_vec(), &kept, &added)?;
    whole.see_through_roles(&mut new.map);

    let grid_coords = [new.coords[0], new.coords[1]];
    let (&events, buffers) = new.added.split_last().expect("the Events were added");
    wait_for_parts(ctx, new.body, events, grid_coords)?;
    // Only for the tiles of the epilogue. If there are none, the parts have waited for all inputs.
    if !whole.once.is_empty() {
        for &wait in &whole.waits {
            copy(ctx, new.body, wait, &mut new.map);
        }
    }

    for &zero in &whole.zeros {
        copy(ctx, new.body, zero, &mut new.map);
    }
    let old_loop = whole.consumer_loop.get_operation();
    let zeros: Vec<Value> = old_loop.deref(ctx).operands().collect();
    let zeros = zeros
        .into_iter()
        .map(|v| new.map.lookup_value_or_default(v));
    let for_op =
        ForOp::new(ctx, BoundExpr::Static(parts), zeros.collect())?.append_to(ctx, new.body);
    let body = for_op.get_body_block(ctx);
    let part = for_op.step_coord(ctx);
    let accums: Vec<Value> = body.deref(ctx).arguments().skip(1).collect();
    let mut sums = Vec::with_capacity(accums.len());
    for ((accum, partial), &buffer) in accums.into_iter().zip(&partials.buffers).zip(buffers) {
        let tile_ty = TypedHandle::<TileType>::from_handle(accum.get_type(ctx), ctx)?;
        let coords = vec![part, grid_coords[0], grid_coords[1]];
        let offset = partial.offset.clone();
        let load = LoadTileOp::new(ctx, buffer, coords, offset, tile_ty)?.append_to(ctx, body);
        let sum = TileAddOp::new(ctx, accum, load.get_result_tile(ctx))?.append_to(ctx, body);
        sums.push(sum.get_result_res(ctx));
    }
    YieldOp::new(ctx, sums).append_to(ctx, body);
    let old_accums: Vec<Value> = old_loop.deref(ctx).results().collect();
    let new_accums = for_op.get_operation().deref(ctx);
    for (old, sum) in old_accums.into_iter().zip(new_accums.results()) {
        new.map.map_value(old, sum);
    }
    drop(new_accums);

    emit_epilogue(ctx, whole, &mut new)?;
    for &signal in &whole.signals {
        copy(ctx, new.body, signal, &mut new.map);
    }
    new.finish(ctx, tasks);
    Ok(())
}

/// Adds the epilogue of `whole` to the merge. A tile that came through a page is loaded where the
/// page was read, and the result is stored where it was written to a page.
fn emit_epilogue(ctx: &mut Context, whole: &WholeTask, new: &mut NewTasks) -> Result<()> {
    // The load behind each page.
    let mut loads: HashMap<Value, LoadAsyncOp> = HashMap::new();
    for &op in &whole.epilogue {
        if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx) {
            let channel = whole.channel(ctx, pop.get_operand_rx(ctx));
            loads.insert(pop.get_result_page(ctx), whole.once[&channel]);
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            let load = loads[&read.get_operand_page(ctx)];
            loads.insert(read.get_result_out_page(ctx), load);
            let buffer = new.map.lookup_value_or_default(load.buffer(ctx));
            let coords = load.coord_operands(ctx).into_iter();
            let coords = coords.map(|c| new.map.lookup_value_or_default(c)).collect();
            let offset = load.offset(ctx);
            let tile = read.get_result_tile(ctx);
            let tile_ty = TypedHandle::<TileType>::from_handle(tile.get_type(ctx), ctx)?;
            let load =
                LoadTileOp::new(ctx, buffer, coords, offset, tile_ty)?.append_to(ctx, new.body);
            new.map.map_value(tile, load.get_result_tile(ctx));
        } else if let Some(write) = Operation::get_op::<WritePageOp>(op, ctx) {
            let store = whole.store;
            let tile = new.map.lookup_value_or_default(write.get_operand_tile(ctx));
            let buffer = new.map.lookup_value_or_default(store.buffer(ctx));
            let coords = store.coord_operands(ctx).into_iter();
            let coords = coords.map(|c| new.map.lookup_value_or_default(c)).collect();
            let offset = store.offset(ctx);
            StoreTileOp::new(ctx, tile, buffer, coords, offset)?.append_to(ctx, new.body);
        } else if is_tile_math(ctx, op) || Operation::is_op::<TileZeroOp>(op, ctx) {
            copy(ctx, new.body, op, &mut new.map);
        }
    }
    Ok(())
}
