//! Split-Argmax: the parts of an argmax Task each scan a slice of columns of one row.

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
    NewTasks, SplitConfig, add_buffer, add_part_events, copy, signal_part, values_used,
    wait_for_parts,
};
use crate::{
    attributes::BoundExpr,
    ops::{
        ArgmaxMergeOp, ArgmaxPartOp, ArgmaxRowsOp, EventSignalOp, EventWaitOp, TasksOp, YieldOp,
    },
    types::HbmBufferType,
};

/// Minimum columns per part so small vocabularies (and unit tests) stay unsplit while large LLM
/// vocabularies spread across many SMs.
const MIN_COLS_PER_PART: i64 = 2048;
/// Cap on parts per row so the single-warp merge remains tiny.
const MAX_SPLIT_ARGMAX: i64 = 64;

/// Splits `tasks` if it runs an `mkt.argmax_rows` over a wide row and there are spare SMs.
/// Returns whether it did. `tasks` itself stays where it is.
pub(super) fn split(ctx: &mut Context, tasks: TasksOp, config: &SplitConfig) -> Result<bool> {
    let Some(whole) = WholeTask::parse(ctx, tasks) else {
        return Ok(false);
    };
    let sms_per_task = config
        .sms_per_task(std::slice::from_ref(&whole.grid_m))
        .unwrap_or(1);
    let (rows, cols, device) = {
        let logits_ty = HbmBufferType::of_value(ctx, whole.argmax.get_operand_logits(ctx))?;
        let Dim::Static(cols) = logits_ty.shape()[1] else {
            return Ok(false);
        };
        (logits_ty.shape()[0].clone(), cols, logits_ty.device())
    };
    let parts = sms_per_task
        .min(cols / MIN_COLS_PER_PART)
        .min(MAX_SPLIT_ARGMAX);
    if parts < 2 {
        return Ok(false);
    }

    let shape = vec![rows, Dim::Static(parts)];
    let partial_vals = add_buffer(ctx, tasks, shape.clone(), DType::F32, device);
    let partial_idxs = add_buffer(ctx, tasks, shape, DType::SI32, device);
    let grid = [whole.grid_m.clone(), BoundExpr::Static(1)];
    let events = add_part_events(ctx, tasks, &grid, parts)?;

    emit_parts(
        ctx,
        tasks,
        &whole,
        partial_vals,
        partial_idxs,
        events,
        parts,
    )?;
    emit_merge(ctx, tasks, &whole, partial_vals, partial_idxs, events)?;
    Ok(true)
}

/// An `mkt.argmax_rows` for one row per Task, with its waits and signals.
struct WholeTask {
    grid_m: BoundExpr,
    waits: Vec<Ptr<Operation>>,
    argmax: ArgmaxRowsOp,
    signals: Vec<Ptr<Operation>>,
}

impl WholeTask {
    /// Takes `tasks` apart, or returns `None` if it does anything else.
    fn parse(ctx: &Context, tasks: TasksOp) -> Option<Self> {
        let grid = tasks.get_attr_grid(ctx).expect("verified TasksOp has grid");
        let [grid_m] = grid.bounds() else {
            return None;
        };
        let (mut waits, mut signals) = (Vec::new(), Vec::new());
        let mut argmax = None;
        for op in tasks.get_body_block(ctx).deref(ctx).iter(ctx) {
            if Operation::is_op::<EventWaitOp>(op, ctx) {
                waits.push(op);
            } else if Operation::is_op::<EventSignalOp>(op, ctx) {
                signals.push(op);
            } else if let Some(op) = Operation::get_op::<ArgmaxRowsOp>(op, ctx) {
                argmax = Some(op);
            } else if !Operation::is_op::<YieldOp>(op, ctx) {
                return None;
            }
        }
        let argmax = argmax.filter(|a| a.tile_m(ctx) == 1)?;
        let body = tasks.get_body_block(ctx).deref(ctx);
        let first_coord = body.arguments().next()?;
        if argmax.get_operand_b_coord(ctx) != first_coord {
            return None;
        }
        Some(Self {
            grid_m: grid_m.clone(),
            waits,
            argmax,
            signals,
        })
    }
}

fn emit_parts(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partial_vals: Value,
    partial_idxs: Value,
    events: Value,
    parts: i64,
) -> Result<()> {
    let argmax = whole.argmax;
    let out = argmax.get_operand_out(ctx);
    let ops = [&whole.waits[..], &[argmax.get_operation()]].concat();
    let mut kept = values_used(ctx, &ops);
    kept.retain(|&value| value != out);
    let grid = vec![
        whole.grid_m.clone(),
        BoundExpr::Static(1),
        BoundExpr::Static(parts),
    ];
    let mut new = NewTasks::new(
        ctx,
        tasks,
        "parts",
        grid,
        &kept,
        &[partial_vals, partial_idxs, events],
    )?;

    for &wait in &whole.waits {
        copy(ctx, new.body, wait, &mut new.map);
    }
    let logits = new
        .map
        .lookup_value_or_default(argmax.get_operand_logits(ctx));
    let part = ArgmaxPartOp::new(
        ctx,
        logits,
        new.added[0],
        new.added[1],
        new.coords[0],
        new.coords[2],
    )?;
    part.get_operation().insert_at_back(new.body, ctx);
    signal_part(ctx, new.body, new.added[2], [new.coords[0], new.coords[1]])?;
    new.finish(ctx, tasks);
    Ok(())
}

fn emit_merge(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    partial_vals: Value,
    partial_idxs: Value,
    events: Value,
) -> Result<()> {
    let out = whole.argmax.get_operand_out(ctx);
    let mut kept = values_used(ctx, &whole.signals);
    kept.push(out);
    let grid = vec![whole.grid_m.clone(), BoundExpr::Static(1)];
    let mut new = NewTasks::new(
        ctx,
        tasks,
        "merge",
        grid,
        &kept,
        &[partial_vals, partial_idxs, events],
    )?;

    wait_for_parts(ctx, new.body, new.added[2], [new.coords[0], new.coords[1]])?;
    let out = new.map.lookup_value_or_default(out);
    let merge = ArgmaxMergeOp::new(ctx, new.added[0], new.added[1], out, new.coords[0])?;
    merge.get_operation().insert_at_back(new.body, ctx);
    for &signal in &whole.signals {
        copy(ctx, new.body, signal, &mut new.map);
    }
    new.finish(ctx, tasks);
    Ok(())
}
