//! From a scheduled `mkg.graph` to an `mkt.graph` in Stage A.
//!
//! | In the `mkg.graph` | In the `mkt.graph` | Where |
//! | --- | --- | --- |
//! | graph input or output | argument of the graph's block | here |
//! | tensor between two ops | `mkt.alloca` | here |
//! | gated edge | `mkt.events` | here |
//! | scheduled op | `mkt.tasks`: grid, waits and signals | `task` |
//! | `mkf.kernel` | the body of its Tasks | `kernel`, `field_tiles` |
//! | structured op | the body of its Tasks | `structured` |
//!
//! Nothing is worked out again that a schedule already says: the Events come from the
//! [`EventPlan`] that verifying the schedules returns, and the loop structure of a Task from
//! `dialect_mks::derive_phases`.

use std::collections::{HashMap, hash_map::Entry};

use common::TypeExt;
use dialect_mkf::{axis::AxisId, ops::kernel::KernelOp};
use dialect_mkg::{
    ops::{GraphOp as MkgGraphOp, OutputOp},
    types::TensorType,
};
use dialect_mks::{
    EdgeEvents, EventPlan, EventSpan, is_schedulable_op, op_schedule, verify_scheduled_graph,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    identifier::Identifier,
    input_err_noloc, input_error_noloc,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, TypedHandle},
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{BoundExpr, TriggerCountsAttr},
    ops::{AllocBufferOp, EventsOp, GraphOp},
    passes::without_repeats,
    types::{EventsType, HbmBufferType},
    verify::verify_mkt_graph,
};

mod field_tiles;
mod kernel;
mod structured;
mod task;

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Reasons why a scheduled `mkg.graph` cannot be lowered.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LowerMksErr {
    #[error("mkg.graph is missing mkg.output terminator")]
    MissingGraphOutput,
    #[error("a scheduled op is malformed")]
    MalformedKernel,
    #[error("unsupported phase structure in Stage-A lowering: {detail}")]
    UnsupportedStructure { detail: &'static str },
    #[error("unsupported op `{op_name}` in Stage-A lowering")]
    UnsupportedOp { op_name: String },
    #[error("graph output {index} is a graph input or repeats an earlier output; copy it first")]
    AliasedOutput { index: usize },
    #[error("axis `{axis}` has no tile or no coordinate where it is needed")]
    UnmappedAxis { axis: AxisId },
}

fn unsupported<T>(detail: &'static str) -> Result<T> {
    input_err_noloc!(LowerMksErr::UnsupportedStructure { detail })
}

// =======================================================================
// Entry Point
// =======================================================================

/// Lowers `graph`, in which every kernel and structured op has a schedule, to a new `mkt.graph` in
/// Stage A. `graph` stays as it is.
///
/// # Errors
///
/// Returns an error if the schedules are not legal, if `graph` uses something that has no lowering
/// yet, or if the new graph fails [`verify_mkt_graph`].
pub fn lower_mks_to_mkt(ctx: &mut Context, graph: MkgGraphOp) -> Result<GraphOp> {
    let event_plan = verify_scheduled_graph(ctx, graph)?;
    let ops = graph.get_entry_block(ctx).deref(ctx).iter(ctx);
    let scheduled: Vec<Ptr<Operation>> = ops.filter(|&op| is_schedulable_op(ctx, op)).collect();

    let (mkt_graph, buffers) = create_graph(ctx, graph, &scheduled)?;
    let entry = mkt_graph.get_entry_block(ctx);
    let buffers_and_events = create_events(ctx, entry, buffers, event_plan)?;

    for (index, &op) in scheduled.iter().enumerate() {
        let name = Identifier::try_from(format!("task_{index}")).expect("valid identifier");
        let schedule =
            op_schedule(ctx, op).ok_or_else(|| input_error_noloc!(LowerMksErr::MalformedKernel))?;
        if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            kernel::lower_kernel(ctx, entry, name, kernel, schedule, &buffers_and_events)?;
        } else {
            structured::lower_structured_op(ctx, entry, name, op, schedule, &buffers_and_events)?;
        }
        let tasks = entry.deref(ctx).get_tail().expect("the Tasks were added");
        let loc = op.deref(ctx).loc().clone();
        tasks.deref_mut(ctx).set_loc(loc);
    }

    verify_mkt_graph(ctx, mkt_graph)?;
    Ok(mkt_graph)
}

// =======================================================================
// HBM Buffers
// =======================================================================

/// Creates the `mkt.graph` and the HBM buffer of every tensor in `graph`. Returns the buffers by
/// tensor.
fn create_graph(
    ctx: &mut Context,
    graph: MkgGraphOp,
    scheduled: &[Ptr<Operation>],
) -> Result<(GraphOp, HashMap<Value, Value>)> {
    let block = graph.get_entry_block(ctx);
    let inputs: Vec<Value> = block.deref(ctx).arguments().collect();
    let terminator = block.deref(ctx).get_terminator(ctx);
    let Some(output_op) = terminator.and_then(|op| Operation::get_op::<OutputOp>(op, ctx)) else {
        return input_err_noloc!(LowerMksErr::MissingGraphOutput);
    };
    let outputs: Vec<Value> = output_op.get_operation().deref(ctx).operands().collect();

    let buffer_types = |tensors: &[Value]| -> Result<Vec<TypeHandle>> {
        let tensors = tensors.iter();
        tensors
            .map(|&tensor| Ok(buffer_type(ctx, tensor)?.into()))
            .collect()
    };
    let (input_tys, output_tys) = (buffer_types(&inputs)?, buffer_types(&outputs)?);
    let name = graph.get_symbol_name(ctx);
    let mkt_graph = GraphOp::new(ctx, name, input_tys, output_tys)?;
    let entry = mkt_graph.get_entry_block(ctx);

    let mut buffers: HashMap<Value, Value> =
        inputs.into_iter().zip(mkt_graph.inputs(ctx)).collect();
    for (index, (tensor, buffer)) in outputs.into_iter().zip(mkt_graph.outputs(ctx)).enumerate() {
        // A tensor has one buffer. If a second output buffer stood for the same tensor, no Task
        // would write the first one, and the caller would read garbage from it.
        if buffers.insert(tensor, buffer).is_some() {
            return input_err_noloc!(LowerMksErr::AliasedOutput { index });
        }
    }
    for &op in scheduled {
        let tensors: Vec<Value> = op.deref(ctx).results().collect();
        for tensor in tensors {
            if let Entry::Vacant(slot) = buffers.entry(tensor) {
                let buffer_ty = buffer_type(ctx, tensor)?;
                let alloc = AllocBufferOp::new(ctx, buffer_ty);
                alloc.get_operation().insert_at_back(entry, ctx);
                slot.insert(alloc.get_result_buf(ctx));
            }
        }
    }
    Ok((mkt_graph, buffers))
}

/// The type of a buffer that holds `tensor`.
fn buffer_type(ctx: &Context, tensor: Value) -> Result<TypedHandle<HbmBufferType>> {
    let (shape, dtype, device) = {
        let tensor = TensorType::of_value(ctx, tensor)?;
        (tensor.shape().to_vec(), tensor.dtype(), tensor.device())
    };
    Ok(HbmBufferType::get(ctx, shape, dtype, device))
}

// =======================================================================
// Events
// =======================================================================

/// An op of the `mkg.graph` and the index of one of its operands or results.
type OpPort = (Ptr<Operation>, usize);

/// What the Tasks of the graph share.
struct BuffersAndEvents {
    /// The HBM buffer of each tensor of the `mkg.graph`.
    buffers: HashMap<Value, Value>,
    /// The Events that an operand waits for, with the edge they order.
    incoming: HashMap<OpPort, (EdgeEvents, Value)>,
    /// The Events that wait for a result, one grid for each operand that reads it.
    outgoing: HashMap<OpPort, Vec<(EdgeEvents, Value)>>,
}

impl BuffersAndEvents {
    /// The grids of Events that wait for result `index` of `op`.
    fn outgoing_events(&self, op: Ptr<Operation>, index: usize) -> &[(EdgeEvents, Value)] {
        self.outgoing.get(&(op, index)).map_or(&[], Vec::as_slice)
    }

    /// The buffers and Events that the Tasks for `op` use, without repetitions: first those of the
    /// operands, then those of the results.
    fn task_operands(&self, ctx: &Context, op: Ptr<Operation>) -> Vec<Value> {
        let mut uses = Vec::new();
        for (index, tensor) in op.deref(ctx).operands().enumerate() {
            uses.push(self.buffers[&tensor]);
            uses.extend(self.incoming.get(&(op, index)).map(|&(_, events)| events));
        }
        for (index, tensor) in op.deref(ctx).results().enumerate() {
            uses.push(self.buffers[&tensor]);
            uses.extend(
                self.outgoing_events(op, index)
                    .iter()
                    .map(|&(_, events)| events),
            );
        }
        without_repeats(uses)
    }
}

/// Adds one `mkt.events` per edge of `plan` to `entry`.
fn create_events(
    ctx: &mut Context,
    entry: Ptr<BasicBlock>,
    buffers: HashMap<Value, Value>,
    plan: EventPlan,
) -> Result<BuffersAndEvents> {
    let mut incoming = HashMap::new();
    let mut outgoing: HashMap<OpPort, Vec<(EdgeEvents, Value)>> = HashMap::new();
    for edge_events in plan.edges {
        let dims = edge_events.dims.iter();
        let bounds = dims.clone().map(|dim| match dim.span {
            EventSpan::WholeDim => BoundExpr::Static(1),
            EventSpan::Tiled(span) => BoundExpr::tiles_in(&dim.extent, span),
        });
        let events_ty = EventsType::get(ctx, bounds.collect());
        let triggers = TriggerCountsAttr::new(dims.map(|dim| dim.trigger).collect());
        let events_op = EventsOp::new(ctx, events_ty, triggers)?;
        events_op.get_operation().insert_at_back(entry, ctx);

        let events = events_op.get_result_events(ctx);
        let edge = edge_events.edge;
        let produced = (edge.producer, edge.producer_result_idx);
        let consumed = (edge.consumer, edge.consumer_operand_idx);
        outgoing
            .entry(produced)
            .or_default()
            .push((edge_events.clone(), events));
        incoming.insert(consumed, (edge_events, events));
    }
    Ok(BuffersAndEvents {
        buffers,
        incoming,
        outgoing,
    })
}
