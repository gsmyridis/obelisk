//! Reads a verified Stage-B (warp-specialized) [`GraphOp`] into a target-neutral
//! [`MegakernelPlan`].
//!
//! Targets emit each role from a template, so the plan must say everything the IR says.
//! Whatever the plan cannot express is refused here: skipping an op would emit a kernel that
//! differs from the one that was verified.
//!
//! This file reads the graph and the shell of every Task family. `gemm.rs` and `consumer.rs`
//! read the roles of a warp-specialized Task, and `structured.rs` the single op of a structured
//! one. `split.rs` reads a family whose Tasks are shared by several SMs. `bindings.rs` keeps track of what a value inside them stands for.

mod bindings;
mod consumer;
mod gemm;
mod split;
mod structured;

use std::collections::BTreeSet;

use common::{Dim, TypeExt};
use dialect_mkt::{
    AllocBufferOp, BoundExpr, EventsOp, EventsType, GraphOp, HbmBufferType, TasksOp,
    is_task_structured, is_task_warp_specialized, verify_mkt_graph,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    operation::Operation,
    printable::Printable,
    value::Value,
};

use self::{
    bindings::{Binding, Bindings},
    split::SplitTasks,
};
use crate::{
    CodegenErr,
    plan::{Buffer, BufferId, EventFamily, MegakernelPlan, TaskFamily, TaskKind},
};

/// Verifies `graph` and reads it into a plan.
///
/// The verifier runs here, whatever the caller did before, so that no kernel is ever emitted from
/// a graph whose race and deadlock freedom is unproven (Criterion 5 in `CLAUDE.md`).
pub fn extract_plan(ctx: &Context, graph: GraphOp) -> Result<MegakernelPlan, CodegenErr> {
    verify_mkt_graph(ctx, graph).map_err(|e| CodegenErr::VerifyFailed {
        message: e.disp(ctx).to_string(),
    })?;

    let mut outer = Bindings::default();
    let entry = graph.get_entry_block(ctx);
    let mut external_buffers = Vec::new();
    for (i, arg) in entry.deref(ctx).arguments().enumerate() {
        external_buffers.push(read_buffer(ctx, arg, format!("buf_{i}"))?);
        outer.bind(arg, Binding::Buffer(BufferId::External(i)));
    }

    let mut internal_buffers = Vec::new();
    let mut events = Vec::new();
    let mut tasks = Vec::new();
    let mut ops = entry.iter(ctx);
    while let Some(op) = ops.next() {
        if let Some(alloca) = Operation::get_op::<AllocBufferOp>(op, ctx) {
            let (id, value) = (internal_buffers.len(), alloca.get_result_buf(ctx));
            internal_buffers.push(read_buffer(ctx, value, format!("alloc_{id}"))?);
            outer.bind(value, Binding::Buffer(BufferId::Internal(id)));
        } else if let Some(decl) = Operation::get_op::<EventsOp>(op, ctx) {
            outer.bind(decl.get_result_events(ctx), Binding::Events(events.len()));
            events.push(read_events(ctx, decl)?);
        } else if let Some(task) = Operation::get_op::<TasksOp>(op, ctx) {
            let rank = task.get_attr_grid(ctx).map_or(0, |g| g.bounds().len());
            let family = if rank == 3 {
                let merge = ops.next();
                let merge = merge.and_then(|op| Operation::get_op::<TasksOp>(op, ctx));
                let merge = merge.ok_or_else(|| {
                    CodegenErr::unsupported("the parts of a Task must be followed by its merge")
                })?;
                let split = SplitTasks {
                    parts: task,
                    merge,
                    outer: &outer,
                    external: &external_buffers,
                    internal: &internal_buffers,
                    events: &events,
                };
                split.read(ctx, tasks.len())?
            } else {
                read_task(ctx, tasks.len(), task, &outer)?
            };
            tasks.push(family);
        } else {
            return Err(unexpected_op(ctx, op, "mkt.graph"));
        }
    }
    if tasks.is_empty() {
        return Err(CodegenErr::unsupported(
            "mkt.graph contains no mkt.tasks ops",
        ));
    }

    Ok(MegakernelPlan {
        graph_name: graph.get_symbol_name(ctx).to_string(),
        sym_dims: symbols(&external_buffers, &internal_buffers, &events, &tasks),
        external_buffers,
        internal_buffers,
        events,
        tasks,
    })
}

fn read_buffer(ctx: &Context, value: Value, name: String) -> Result<Buffer, CodegenErr> {
    let ty = HbmBufferType::of_value(ctx, value)
        .map_err(|_| CodegenErr::unsupported(format!("`{name}` is not mkt.gbuffer")))?;
    if ty.shape().is_empty() {
        return Err(CodegenErr::unsupported(format!("`{name}` has rank 0")));
    }
    Ok(Buffer {
        name,
        shape: ty.shape().to_vec(),
        dtype: ty.dtype(),
        device: ty.device(),
    })
}

fn read_events(ctx: &Context, decl: EventsOp) -> Result<EventFamily, CodegenErr> {
    let ty = EventsType::of_value(ctx, decl.get_result_events(ctx))
        .map_err(|_| CodegenErr::unsupported("mkt.events result is not mkt.events"))?;
    let triggers = decl
        .get_attr_triggers(ctx)
        .ok_or_else(|| CodegenErr::unsupported("mkt.events missing triggers attribute"))?;
    Ok(EventFamily {
        bounds: ty.bounds().to_vec(),
        triggers: triggers.triggers().to_vec(),
    })
}

/// Reads one `mkt.tasks`. Its body sees the grid coordinates, then its operands.
fn read_task(
    ctx: &Context,
    index: usize,
    task: TasksOp,
    outer: &Bindings,
) -> Result<TaskFamily, CodegenErr> {
    let name = task.get_symbol_name(ctx).to_string();
    let is_structured = is_task_structured(ctx, task);
    if !is_structured && !is_task_warp_specialized(ctx, task) {
        return Err(CodegenErr::NotWarpSpecialized { task: name });
    }
    let grid = task
        .get_attr_grid(ctx)
        .ok_or_else(|| CodegenErr::unsupported(format!("task `@{name}` missing grid attribute")))?
        .bounds()
        .to_vec();
    let bindings = outer.enter_task(ctx, task, grid.len(), &name)?;
    if is_structured {
        structured::read_task(ctx, index, name, task, &grid, &bindings)
    } else {
        gemm::read_task(ctx, index, name, task, &grid, bindings)
    }
}

/// Every symbolic size the plan mentions, sorted.
fn symbols(
    external: &[Buffer],
    internal: &[Buffer],
    events: &[EventFamily],
    tasks: &[TaskFamily],
) -> Vec<String> {
    let dims = external.iter().chain(internal).flat_map(|b| &b.shape);
    let in_dims = dims.filter_map(|dim| match dim {
        Dim::Symbolic(sym) => Some(sym.to_string()),
        Dim::Static(_) => None,
    });
    let task_bounds = tasks.iter().flat_map(|task| match &task.kind {
        TaskKind::Gemm(g) => vec![&g.grid[0], &g.grid[1], &g.num_steps],
        TaskKind::Gather(g) => vec![&g.grid_m],
        TaskKind::Attention(a) => vec![&a.grid_m],
        TaskKind::Argmax(a) => vec![&a.grid_m],
    });
    let bounds = events.iter().flat_map(|e| &e.bounds).chain(task_bounds);
    let in_bounds = bounds.filter_map(|bound| match bound {
        BoundExpr::CeilDiv { sym, .. } => Some(sym.to_string()),
        BoundExpr::Static(_) => None,
    });
    let sorted: BTreeSet<String> = in_dims.chain(in_bounds).collect();
    sorted.into_iter().collect()
}

// =======================================================================
// Shared by the Task Readers
// =======================================================================

fn unexpected_op(ctx: &Context, op: Ptr<Operation>, place: &str) -> CodegenErr {
    let opid = Operation::get_opid(op, ctx);
    CodegenErr::unsupported(format!("unexpected op `{opid}` in {place}"))
}

/// Fills `slot`, refusing a second value: the plan has room for one.
fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    what: &str,
    task_name: &str,
) -> Result<(), CodegenErr> {
    if slot.replace(value).is_some() {
        return Err(CodegenErr::unsupported(format!(
            "`@{task_name}` has more than one {what}"
        )));
    }
    Ok(())
}
