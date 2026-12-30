//! Reads a structured Task: one row-wise op that the target's runtime implements as a whole,
//! between the Event waits and signals around it.

use common::OptionalInputs;
use dialect_mkt::{
    ArgmaxRowsOp, BoundExpr, DecodeAttentionOp, EventSignalOp, EventWaitOp, GatherRowsOp, TasksOp,
    TopKSoftmaxRowsOp, YieldOp,
};
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

use super::{bindings::Bindings, set_once, unexpected_op};
use crate::{
    CodegenErr,
    plan::{
        ArgmaxTask, AttentionInputs, AttentionTask, EventRef, GatherTask, TaskFamily, TaskKind,
        TopKSoftmaxTask,
    },
};

pub fn read_task(
    ctx: &Context,
    index: usize,
    name: String,
    task: TasksOp,
    grid: &[BoundExpr],
    bindings: &Bindings,
) -> Result<TaskFamily, CodegenErr> {
    let grid = match grid {
        [m, n] => [m.clone(), n.clone()],
        [m] => [m.clone(), BoundExpr::Static(1)],
        _ => unreachable!("the caller reads grids of one or two axes"),
    };
    let place = format!("structured task `@{name}`");
    let read = |op| read_structured_op(ctx, op, bindings);
    let (task_waits, kind, signals) = read_only_op(ctx, [&name, &place], task, bindings, read)?;
    Ok(TaskFamily {
        index,
        name,
        grid,
        task_waits,
        signals,
        kind,
        split: None,
    })
}

/// The waits of `tasks`, what `read` makes of their only other op, and their signals. `read`
/// returns `None` for an op that it does not know. `place` is what errors call the Tasks.
pub fn read_only_op<T>(
    ctx: &Context,
    [name, place]: [&str; 2],
    tasks: TasksOp,
    bindings: &Bindings,
    read: impl Fn(Ptr<Operation>) -> Result<Option<T>, CodegenErr>,
) -> Result<(Vec<EventRef>, T, Vec<EventRef>), CodegenErr> {
    let (mut waits, mut signals, mut only) = (Vec::new(), Vec::new(), None);
    for op in tasks.get_body_block(ctx).iter(ctx) {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            waits.push(bindings.event(ctx, &wait)?);
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.event(ctx, &signal)?);
        } else if let Some(op) = read(op)? {
            set_once(&mut only, op, "structured op", name)?;
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            return Err(unexpected_op(ctx, op, place));
        }
    }
    let only =
        only.ok_or_else(|| CodegenErr::unsupported(format!("{place} has no structured op")))?;
    Ok((waits, only, signals))
}

/// Reads `op` if it is a structured op.
fn read_structured_op(
    ctx: &Context,
    op: Ptr<Operation>,
    bindings: &Bindings,
) -> Result<Option<TaskKind>, CodegenErr> {
    let buffer = |value| bindings.buffer(value);
    let kind = if let Some(op) = Operation::get_op::<GatherRowsOp>(op, ctx) {
        TaskKind::Gather(GatherTask {
            tile_m: op.tile_m(ctx),
            table: buffer(op.get_operand_table(ctx))?,
            indices: buffer(op.get_operand_indices(ctx))?,
            out: buffer(op.get_operand_out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<DecodeAttentionOp>(op, ctx) {
        TaskKind::Attention(AttentionTask {
            tile_m: op.tile_m(ctx),
            config: op.config(ctx),
            inputs: attention_inputs(bindings, &op.inputs(ctx))?,
            out: buffer(op.out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<ArgmaxRowsOp>(op, ctx) {
        TaskKind::Argmax(ArgmaxTask {
            tile_m: op.tile_m(ctx),
            logits: buffer(op.get_operand_logits(ctx))?,
            out: buffer(op.get_operand_out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<TopKSoftmaxRowsOp>(op, ctx) {
        TaskKind::TopKSoftmax(TopKSoftmaxTask {
            tile_m: op.tile_m(ctx),
            logits: buffer(op.get_operand_logits(ctx))?,
            probs: buffer(op.get_operand_probs(ctx))?,
            indices: buffer(op.get_operand_indices(ctx))?,
        })
    } else {
        return Ok(None);
    };
    Ok(Some(kind))
}

/// Reads the inputs that whole Tasks and parts have in common, in the order of
/// [`DecodeAttentionOp::inputs`].
pub fn attention_inputs(
    bindings: &Bindings,
    inputs: &[Value],
) -> Result<AttentionInputs, CodegenErr> {
    let buffers = inputs.iter().map(|&input| bindings.buffer(input));
    let buffers = buffers.collect::<Result<Vec<_>, _>>()?;
    let &[qkv, k_cache, v_cache, cos, sin, pos, ref optional @ ..] = &buffers[..] else {
        return Err(CodegenErr::unsupported("attention misses an input"));
    };
    let Some(OptionalInputs { qk_norm, sinks }) = OptionalInputs::of(optional) else {
        return Err(CodegenErr::unsupported("attention has too many inputs"));
    };
    Ok(AttentionInputs {
        qkv,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        qk_norm,
        sinks,
    })
}
