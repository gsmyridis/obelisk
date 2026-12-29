//! Split-KV and Split-Argmax: the parts of a structured Task each read a slice of its input.
//!
//! The parts of a decode attention Task share the cached tokens, and those of an argmax Task the
//! columns of its row. Each part finds its own slice, so the pass only decides how many there are.

use common::{DType, Dim, TypeExt};
use pliron::{
    context::{Context, Ptr},
    irbuild::cloning::IrMapping,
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
        ArgmaxMergeOp, ArgmaxPartOp, ArgmaxRowsOp, AttentionMergeOp, AttentionPartOp,
        DecodeAttentionOp, EventSignalOp, EventWaitOp, TasksOp, YieldOp, partials_shape,
    },
    types::HbmBufferType,
};

/// Splits `tasks` if it runs a [`SplitOp`] and there are SMs to share its Tasks. Returns whether it
/// did. `tasks` itself stays where it is.
pub(super) fn split(ctx: &mut Context, tasks: TasksOp, config: &SplitConfig) -> Result<bool> {
    let Some(whole) = WholeTask::parse(ctx, tasks) else {
        return Ok(false);
    };
    let sms_per_task = config.sms_per_task(&whole.grid).unwrap_or(1);
    let parts = sms_per_task.min(whole.op.max_parts(ctx, config)?);
    if parts < 2 {
        return Ok(false);
    }

    // The block argument has the type of the graph value.
    let device = HbmBufferType::of_value(ctx, whole.op.out(ctx))?.device();
    let mut added = Vec::new();
    for (shape, dtype) in whole.op.partials(ctx, parts)? {
        added.push(add_buffer(ctx, tasks, shape, dtype, device));
    }
    added.push(add_part_events(ctx, tasks, &whole.grid, parts)?);

    emit_parts(ctx, tasks, &whole, &added, parts)?;
    emit_merge(ctx, tasks, &whole, &added)?;
    Ok(true)
}

// =======================================================================
// The Ops That Can Be Split
// =======================================================================

/// A structured op that has a form for its parts and one for their merge.
#[derive(Clone, Copy)]
enum SplitOp {
    Attention(DecodeAttentionOp),
    Argmax(ArgmaxRowsOp),
}

impl SplitOp {
    fn of(ctx: &Context, op: Ptr<Operation>) -> Option<Self> {
        Operation::get_op(op, ctx)
            .map(Self::Attention)
            .or_else(|| Operation::get_op(op, ctx).map(Self::Argmax))
    }

    fn operation(self) -> Ptr<Operation> {
        match self {
            Self::Attention(op) => op.get_operation(),
            Self::Argmax(op) => op.get_operation(),
        }
    }

    fn out(self, ctx: &Context) -> Value {
        match self {
            Self::Attention(op) => op.out(ctx),
            Self::Argmax(op) => op.get_operand_out(ctx),
        }
    }

    /// The rows of a Task, and the coordinates that select what it computes.
    fn tile(self, ctx: &Context) -> (i64, Vec<Value>) {
        match self {
            Self::Attention(op) => (op.tile_m(ctx), vec![op.b_coord(ctx), op.hkv_coord(ctx)]),
            Self::Argmax(op) => (op.tile_m(ctx), vec![op.get_operand_b_coord(ctx)]),
        }
    }

    fn max_parts(self, ctx: &Context, config: &SplitConfig) -> Result<i64> {
        Ok(match self {
            Self::Attention(op) => {
                let most = i64::from(config.max_split_kv);
                match op.config(ctx).sliding_window {
                    // The new token is not in the cache yet.
                    Some(tokens) => {
                        let loads = (tokens - 1) / i64::from(config.kv_tokens_at_once);
                        let rest = (tokens - 1) % i64::from(config.kv_tokens_at_once);
                        most.min(loads + i64::from(rest > 0))
                    }
                    // How many tokens there are to share is only known at run time.
                    None => most,
                }
            }
            Self::Argmax(op) => {
                let logits = HbmBufferType::of_value(ctx, op.get_operand_logits(ctx))?;
                match logits.shape()[1] {
                    Dim::Static(cols) => (cols / i64::from(config.min_argmax_cols))
                        .min(config.max_split_argmax.into()),
                    Dim::Symbolic(_) => 1,
                }
            }
        })
    }

    /// The shape and dtype of each buffer for what the parts find.
    fn partials(self, ctx: &Context, parts: i64) -> Result<Vec<(Vec<Dim>, DType)>> {
        let rows = HbmBufferType::of_value(ctx, self.out(ctx))?.shape()[0].clone();
        let parts = Dim::Static(parts);
        Ok(match self {
            Self::Attention(op) => {
                vec![(partials_shape(rows, parts, op.config(ctx)), DType::F32)]
            }
            Self::Argmax(_) => {
                let shape = vec![rows, parts];
                vec![(shape.clone(), DType::F32), (shape, DType::SI32)]
            }
        })
    }

    /// The op of a part. `map` says what stands for the operands of the whole op.
    fn build_part(
        self,
        ctx: &mut Context,
        map: &IrMapping,
        partials: &[Value],
        coords: [Value; 3],
    ) -> Result<Ptr<Operation>> {
        Ok(match self {
            Self::Attention(op) => {
                let inputs = op.inputs(ctx).into_iter();
                let inputs: Vec<Value> = inputs.map(|v| map.lookup_value_or_default(v)).collect();
                let config = op.config(ctx);
                AttentionPartOp::new(ctx, &inputs, partials[0], coords, config)?.get_operation()
            }
            Self::Argmax(op) => {
                let logits = map.lookup_value_or_default(op.get_operand_logits(ctx));
                let [row, _, part] = coords;
                ArgmaxPartOp::new(ctx, logits, partials[0], partials[1], row, part)?.get_operation()
            }
        })
    }

    /// The op that writes the tile of a Task to `out`.
    fn build_merge(
        self,
        ctx: &mut Context,
        partials: &[Value],
        out: Value,
        coords: [Value; 2],
    ) -> Result<Ptr<Operation>> {
        Ok(match self {
            Self::Attention(op) => {
                let config = op.config(ctx);
                AttentionMergeOp::new(ctx, partials[0], out, coords, config)?.get_operation()
            }
            Self::Argmax(_) => {
                ArgmaxMergeOp::new(ctx, partials[0], partials[1], out, coords[0])?.get_operation()
            }
        })
    }
}

// =======================================================================
// Reading the Whole Task and Writing Its Halves
// =======================================================================

/// A [`SplitOp`] for one row per Task, with its waits and signals.
struct WholeTask {
    /// The grid of the Tasks. If that has one axis, the second one here has size 1.
    grid: [BoundExpr; 2],
    waits: Vec<Ptr<Operation>>,
    op: SplitOp,
    signals: Vec<Ptr<Operation>>,
}

impl WholeTask {
    /// Takes `tasks` apart, or returns `None` if it does anything else.
    fn parse(ctx: &Context, tasks: TasksOp) -> Option<Self> {
        let (mut waits, mut signals) = (Vec::new(), Vec::new());
        let mut split_op = None;
        let body = tasks.get_body_block(ctx).deref(ctx);
        for op in body.iter(ctx) {
            if Operation::is_op::<EventWaitOp>(op, ctx) {
                waits.push(op);
            } else if Operation::is_op::<EventSignalOp>(op, ctx) {
                signals.push(op);
            } else if let Some(op) = SplitOp::of(ctx, op) {
                split_op = Some(op);
            } else if !Operation::is_op::<YieldOp>(op, ctx) {
                return None;
            }
        }
        let op = split_op?;
        let (rows, coords) = op.tile(ctx);
        let grid = tasks.get_attr_grid(ctx).expect("verified TasksOp has grid");
        let grid = grid.bounds();
        let one_op_per_task = rows == 1
            && grid.len() == coords.len()
            && body.arguments().take(coords.len()).eq(coords);
        let grid = match grid {
            [m] => [m.clone(), BoundExpr::Static(1)],
            [m, n] => [m.clone(), n.clone()],
            _ => return None,
        };
        one_op_per_task.then_some(Self {
            grid,
            waits,
            op,
            signals,
        })
    }
}

/// `added` holds the buffers for partial results, then the Events of the parts.
fn emit_parts(
    ctx: &mut Context,
    tasks: TasksOp,
    whole: &WholeTask,
    added: &[Value],
    parts: i64,
) -> Result<()> {
    let out = whole.op.out(ctx);
    let ops = [&whole.waits[..], &[whole.op.operation()]].concat();
    let mut kept = values_used(ctx, &ops);
    kept.retain(|&value| value != out);
    let grid = [&whole.grid[..], &[BoundExpr::Static(parts)]].concat();
    let mut new = NewTasks::new(ctx, tasks, "parts", grid, &kept, added)?;

    for &wait in &whole.waits {
        copy(ctx, new.body, wait, &mut new.map);
    }
    let (events, partials) = new.added.split_last().expect("the Events are added");
    let coords = [new.coords[0], new.coords[1], new.coords[2]];
    let part = whole.op.build_part(ctx, &new.map, partials, coords)?;
    part.insert_at_back(new.body, ctx);
    signal_part(ctx, new.body, *events, [coords[0], coords[1]])?;
    new.finish(ctx, tasks);
    Ok(())
}

/// `added` is as in [`emit_parts`].
fn emit_merge(ctx: &mut Context, tasks: TasksOp, whole: &WholeTask, added: &[Value]) -> Result<()> {
    let out = whole.op.out(ctx);
    let mut kept = values_used(ctx, &whole.signals);
    kept.push(out);
    let mut new = NewTasks::new(ctx, tasks, "merge", whole.grid.to_vec(), &kept, added)?;

    let (events, partials) = new.added.split_last().expect("the Events are added");
    let coords = [new.coords[0], new.coords[1]];
    wait_for_parts(ctx, new.body, *events, coords)?;
    let out = new.map.lookup_value_or_default(out);
    let merge = whole.op.build_merge(ctx, partials, out, coords)?;
    merge.insert_at_back(new.body, ctx);
    for &signal in &whole.signals {
        copy(ctx, new.body, signal, &mut new.map);
    }
    new.finish(ctx, tasks);
    Ok(())
}
