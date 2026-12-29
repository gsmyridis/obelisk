//! Lowers `mkg.gather`, `mkg.decode_attention`, `mkg.argmax` and `mkg.top_k_softmax`, each to Tasks that run one structured op.

use common::TypeExt;
use dialect_mkf::axis::AxisId;
use dialect_mkg::{
    interfaces::{DimRead, StructuredOpInterface},
    ops::{ArgmaxOp, DecodeAttentionOp as MkgDecodeAttentionOp, GatherOp, TopKSoftmaxOp},
    types::TensorType,
};
use dialect_mks::ScheduleAttr;
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    identifier::Identifier,
    input_err_noloc, input_error_noloc,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{BuffersAndEvents, LowerMksErr, task::TaskBuilder};
use crate::ops::{ArgmaxRowsOp, DecodeAttentionOp, GatherRowsOp, TopKSoftmaxRowsOp};

/// Adds the `mkt.tasks` for the structured op `source` to `entry`. The grid tiles the first
/// dimensions of the result, in order.
pub(super) fn lower_structured_op(
    ctx: &mut Context,
    entry: Ptr<BasicBlock>,
    name: Identifier,
    source: Ptr<Operation>,
    schedule: ScheduleAttr,
    graph: &BuffersAndEvents,
) -> Result<()> {
    let result = source.deref(ctx).get_result(0);
    let out_shape = TensorType::of_value(ctx, result)?.shape().to_vec();
    let grid_axes: Vec<AxisId> = schedule.grid().iter().map(|at| at.axis).collect();
    let in_axes = axes_read(ctx, source, &grid_axes)?;
    let task = TaskBuilder::new(ctx, entry, name, source, schedule, &out_shape, graph)?;

    for (input, axes) in in_axes.iter().enumerate() {
        // The op has no stream steps, so every wait comes before it.
        let granularity = task.schedule.wait_granularity(input);
        task.wait_for_input(ctx, task.body, granularity, input, axes, &task.grid_coords)?;
    }
    let op = structured_task_op(ctx, source, &task, &grid_axes)?;
    op.insert_at_back(task.body, ctx);
    let out_axes: Vec<Option<AxisId>> = grid_axes.into_iter().map(Some).collect();
    let num_outputs = source.deref(ctx).get_num_results();
    for output in 0..num_outputs {
        task.signal_output(ctx, output, &out_axes)?;
    }
    task.finish(ctx);
    Ok(())
}

/// For each operand of `source`, the grid axis that indexes each of its dimensions, or `None` for
/// a dimension that every Task reads whole.
fn axes_read(
    ctx: &Context,
    source: Ptr<Operation>,
    grid_axes: &[AxisId],
) -> Result<Vec<Vec<Option<AxisId>>>> {
    let source_op = Operation::get_op_dyn(source, ctx);
    let structured = op_cast::<dyn StructuredOpInterface>(&*source_op)
        .ok_or_else(|| input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let num_inputs = source.deref(ctx).get_num_operands();
    let axis_of = |read: DimRead| match read {
        DimRead::Whole => None,
        DimRead::Axis(axis) => Some(grid_axes[axis]),
    };
    let axes = (0..num_inputs).map(|input| {
        let reads = structured.operand_reads(ctx, input);
        reads.into_iter().map(axis_of).collect()
    });
    Ok(axes.collect())
}

/// Creates the op that computes one Task's part of `source`.
fn structured_task_op(
    ctx: &mut Context,
    source: Ptr<Operation>,
    task: &TaskBuilder,
    grid_axes: &[AxisId],
) -> Result<Ptr<Operation>> {
    let inputs: Vec<Value> = (0..source.deref(ctx).get_num_operands())
        .map(|i| task.input(ctx, i))
        .collect();
    let out = task.output(ctx, 0);
    let rows_per_task = task.schedule.grid()[0].tile_size;
    let row_coord = task.grid_coords[&grid_axes[0]];

    if Operation::is_op::<GatherOp>(source, ctx) {
        let [table, indices] = inputs[..] else {
            return input_err_noloc!(LowerMksErr::MalformedKernel);
        };
        let gather = GatherRowsOp::new(ctx, table, indices, out, row_coord, rows_per_task)?;
        Ok(gather.get_operation())
    } else if let Some(attention) = Operation::get_op::<MkgDecodeAttentionOp>(source, ctx) {
        let config = attention.config(ctx);
        let kv_head_coord = task.grid_coords[&grid_axes[1]];
        let coords = [row_coord, kv_head_coord];
        let op = DecodeAttentionOp::new(ctx, &inputs, out, coords, rows_per_task, config)?;
        Ok(op.get_operation())
    } else if Operation::is_op::<ArgmaxOp>(source, ctx) {
        let argmax = ArgmaxRowsOp::new(ctx, inputs[0], out, row_coord, rows_per_task)?;
        Ok(argmax.get_operation())
    } else if Operation::is_op::<TopKSoftmaxOp>(source, ctx) {
        let outs = [out, task.output(ctx, 1)];
        let top_k = TopKSoftmaxRowsOp::new(ctx, inputs[0], outs, row_coord, rows_per_task)?;
        Ok(top_k.get_operation())
    } else {
        let op_name = Operation::get_opid(source, ctx).to_string();
        input_err_noloc!(LowerMksErr::UnsupportedOp { op_name })
    }
}
