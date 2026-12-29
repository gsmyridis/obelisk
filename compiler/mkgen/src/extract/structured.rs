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
        ArgmaxTask, AttentionInputs, AttentionTask, GatherTask, TaskFamily, TaskKind,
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
    let mut task_waits = Vec::new();
    let mut signals = Vec::new();
    let mut kind: Option<TaskKind> = None;
    for op in task.get_body_block(ctx).iter(ctx) {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            task_waits.push(bindings.awaited_event(ctx, wait)?);
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.signalled_event(ctx, signal)?);
        } else if let Some(read) = read_structured_op(ctx, op, &grid[0], bindings)? {
            set_once(&mut kind, read, "structured op", &name)?;
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            return Err(unexpected_op(
                ctx,
                op,
                &format!("structured task `@{name}`"),
            ));
        }
    }
    let kind = kind.ok_or_else(|| {
        CodegenErr::unsupported(format!(
            "structured task `@{name}` has no structured body op"
        ))
    })?;
    Ok(TaskFamily {
        index,
        name,
        task_waits,
        signals,
        kind,
        split: None,
    })
}

/// Reads `op` if it is a structured op.
fn read_structured_op(
    ctx: &Context,
    op: Ptr<Operation>,
    grid_m: &BoundExpr,
    bindings: &Bindings,
) -> Result<Option<TaskKind>, CodegenErr> {
    let buffer = |value| bindings.buffer(value);
    let grid_m = grid_m.clone();
    let kind = if let Some(op) = Operation::get_op::<GatherRowsOp>(op, ctx) {
        TaskKind::Gather(GatherTask {
            grid_m,
            tile_m: op.tile_m(ctx),
            table: buffer(op.get_operand_table(ctx))?,
            indices: buffer(op.get_operand_indices(ctx))?,
            out: buffer(op.get_operand_out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<DecodeAttentionOp>(op, ctx) {
        TaskKind::Attention(AttentionTask {
            grid_m,
            tile_m: op.tile_m(ctx),
            config: op.config(ctx),
            inputs: attention_inputs(bindings, &op.inputs(ctx))?,
            out: buffer(op.out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<ArgmaxRowsOp>(op, ctx) {
        TaskKind::Argmax(ArgmaxTask {
            grid_m,
            tile_m: op.tile_m(ctx),
            logits: buffer(op.get_operand_logits(ctx))?,
            out: buffer(op.get_operand_out(ctx))?,
        })
    } else if let Some(op) = Operation::get_op::<TopKSoftmaxRowsOp>(op, ctx) {
        TaskKind::TopKSoftmax(TopKSoftmaxTask {
            grid_m,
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
