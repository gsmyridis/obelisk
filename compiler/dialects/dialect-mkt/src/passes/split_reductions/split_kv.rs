//! Split-KV: the parts of a decode attention Task each attend to a slice of the cached tokens.

use common::{DType, Dim, TypeExt};
use pliron::{
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{
    NewTasks, SplitConfig, add_buffer, add_part_events, copy, grid_2d, signal_part, values_used,
    wait_for_parts,
};
use crate::{
    attributes::BoundExpr,
    ops::{
        AttentionMergeOp, AttentionPartOp, DecodeAttentionOp, EventSignalOp, EventWaitOp, TasksOp,
        YieldOp, partials_shape,
    },
    types::HbmBufferType,
};

/// Splits `tasks` if it runs an `mkt.decode_attn` and there are SMs to share its Tasks. Returns
/// whether it did. `tasks` itself stays where it is.
///
/// There are as many parts as there are SMs for. How many tokens each gets is only known at run
/// time.
pub(super) fn split(ctx: &mut Context, tasks: TasksOp, config: &SplitConfig) -> Result<bool> {
    let Some(whole) = WholeTask::parse(ctx, tasks) else {
        return Ok(false);
    };
    let sms_per_task = config.sms_per_task(&whole.grid).unwrap_or(1);
    let parts = sms_per_task.min(config.max_split_kv.into());
    if parts < 2 {
        return Ok(false);
    }

    let attention = whole.attention;
    let config = attention.config(ctx);
    let (rows, device) = {
        // The block argument has the type of the graph value.
        let out = HbmBufferType::of_value(ctx, attention.out(ctx))?;
        (out.shape()[0].clone(), out.device())
    };
    let shape = partials_shape(rows, Dim::Static(parts), config);
    let partials = add_buffer(ctx, tasks, shape, DType::F32, device);
    let events = add_part_events(ctx, tasks, &whole.grid, parts)?;

    emit_parts(ctx, tasks, &whole, partials, events, parts)?;
    emit_merge(ctx, tasks, &whole, partials, events)?;
    Ok(true)
}

/// An `mkt.decode_attn` for one sequence, with its waits and signals.
struct WholeTask {
    grid: [BoundExpr; 2],
    waits: Vec<Ptr<Operation>>,
    attention: DecodeAttentionOp,
    signals: Vec<Ptr<Operation>>,
}

impl WholeTask {
    /// Takes `tasks` apart, or returns `None` if it does anything else.
    fn parse(ctx: &Context, tasks: TasksOp) -> Option<Self> {
        let grid = grid_2d(ctx, tasks)?;
        let (mut waits, mut signals) = (Vec::new(), Vec::new());
        let mut attention = None;
        for op in tasks.get_body_block(ctx).deref(ctx).iter(ctx) {
            if Operation::is_op::<EventWaitOp>(op, ctx) {
                waits.push(op);
            } else if Operation::is_op::<EventSignalOp>(op, ctx) {
                signals.push(op);
            } else if let Some(op) = Operation::get_op::<DecodeAttentionOp>(op, ctx) {
                attention = Some(op);
            } else if !Operation::is_op::<YieldOp>(op, ctx) {
                return None;
            }
        }
        let attention = attention.filter(|a| a.tile_m(ctx) == 1)?;
        let body = tasks.get_body_block(ctx).deref(ctx);
        let coords = [attention.b_coord(ctx), attention.hkv_coord(ctx)];
        let one_task_per_head = body.arguments().take(2).eq(coords);
        one_task_per_head.then_some(Self {
            grid,
            waits,
            attention,
            signals,
        })
    }
}

fn emit_parts(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partials: Value,
    events: Value,
    parts: i64,
) -> Result<()> {
    let attention = whole.attention;
    let out = attention.out(ctx);
    let ops = [&whole.waits[..], &[attention.get_operation()]].concat();
    let mut kept = values_used(ctx, &ops);
    kept.retain(|&value| value != out);
    let grid = [&whole.grid[..], &[BoundExpr::Static(parts)]].concat();
    let mut new = NewTasks::new(ctx, tasks, "parts", grid, &kept, &[partials, events])?;

    for &wait in &whole.waits {
        copy(ctx, new.body, wait, &mut new.map);
    }
    let inputs: Vec<Value> = attention
        .inputs(ctx)
        .into_iter()
        .map(|input| new.map.lookup_value_or_default(input))
        .collect();
    let (coords, config) = (new.coords.clone(), attention.config(ctx));
    let coords: [Value; 3] = coords.try_into().expect("the grid of the parts is 3D");
    let part = AttentionPartOp::new(ctx, &inputs, new.added[0], coords, config)?;
    part.get_operation().insert_at_back(new.body, ctx);
    signal_part(ctx, new.body, new.added[1], [coords[0], coords[1]])?;
    new.finish(ctx, tasks);
    Ok(())
}

fn emit_merge(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partials: Value,
    events: Value,
) -> Result<()> {
    let attention = whole.attention;
    let out = attention.out(ctx);
    let mut kept = values_used(ctx, &whole.signals);
    kept.push(out);
    let grid = whole.grid.to_vec();
    let mut new = NewTasks::new(ctx, tasks, "merge", grid, &kept, &[partials, events])?;

    let coords = [new.coords[0], new.coords[1]];
    wait_for_parts(ctx, new.body, new.added[1], coords)?;
    let (out, config) = (new.map.lookup_value_or_default(out), attention.config(ctx));
    let merge = AttentionMergeOp::new(ctx, new.added[0], out, coords, config)?;
    merge.get_operation().insert_at_back(new.body, ctx);
    for &signal in &whole.signals {
        copy(ctx, new.body, signal, &mut new.map);
    }
    new.finish(ctx, tasks);
    Ok(())
}
