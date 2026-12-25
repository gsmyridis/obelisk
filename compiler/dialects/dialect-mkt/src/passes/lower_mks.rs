//! Stage A lowering: scheduled `mkg.graph` (`mkf.kernel` + `#mks.schedule`) →
//! unspecialized `mkt.graph` (logical HBM buffers, exact cross-SM Events, and
//! sequential tiled `mkt.tasks` bodies).
//!
//! Zero raising (Design Criterion 1): consumes `dialect-mks`'s verified
//! [`EventPlan`] and demand-driven [`KernelPhases`] directly without
//! rediscovering tile footprints, stream phases, or trigger counts.

use std::collections::{HashMap, hash_map::Entry};

type EdgeRef = (usize, Value);
type ProducerEdgeMap = HashMap<(Ptr<Operation>, usize), Vec<EdgeRef>>;
type ConsumerEdgeMap = HashMap<(Ptr<Operation>, usize), EdgeRef>;

use common::{Combiner, Dim, TypeExt};
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::{
        constant::ConstOp,
        contract::ContractOp,
        elementwise::{AddOp, CastOp, MulOp, ReluOp, RsqrtOp, SiluOp},
        kernel::KernelOp,
        reduce::ReduceOp,
    },
    types::FieldType,
};
use dialect_mkg::{
    interfaces::{DimRead, StructuredOpInterface},
    ops::{ArgmaxOp, AttentionOp, GatherOp, GraphOp as MkgGraphOp, OutputOp},
    types::TensorType,
};
use dialect_mks::{
    AxisPlacement, EdgeEventSpec, EventSpan, PhaseBody, ScheduleAttr, WaitGranularity,
    attributes::{KernelScheduleExt, op_schedule},
    derive_phases, is_schedulable_op, verify_scheduled_graph,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    identifier::Identifier,
    input_err_noloc,
    linked_list::ContainsLinkedList,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, TypedHandle},
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{
        BoundExpr, BoundsAttr, EventCoordAttr, EventCoordEntry, EventTriggerAttr, PadFill,
        TileOffsetAttr, TileOffsetEntry,
    },
    ops::{
        AllocaOp, ArgmaxRowsOp, DecodeAttnOp, EventSignalOp, EventWaitOp, EventsOp, ForOp,
        GatherRowsOp, GraphOp, LoadTileOp, MmaOp, StoreTileOp, TasksOp, TileAddOp, TileBroadcastOp,
        TileCastOp, TileConstOp, TileMulOp, TileReduceOp, TileReluOp, TileRsqrtOp, TileSiluOp,
        TileZeroOp, YieldOp,
    },
    types::{EventsType, GBufferType, TileType},
    verify::verify_mkt_graph,
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LowerMksErr {
    #[error("mkg.graph is missing mkg.output terminator")]
    MissingGraphOutput,
    #[error("mkf.kernel header is malformed")]
    MalformedKernel,
    #[error("unsupported phase structure in Stage-A lowering: {detail}")]
    UnsupportedStructure { detail: &'static str },
    #[error("unsupported mkf op `{op_name}` in Stage-A lowering")]
    UnsupportedOp { op_name: String },
    #[error("graph output {index} is a graph input or repeats an earlier output; copy it first")]
    AliasedOutput { index: usize },
    #[error("expected axis `{axis}` to be mapped in lowering coordinate scope")]
    UnmappedAxis { axis: AxisId },
}

// =======================================================================
// Entry Point
// =======================================================================

/// Lowers a verified, scheduled `mkg.graph` into a verified Stage-A
/// [`GraphOp`] with 1-to-1 logical HBM buffers, exact cross-SM
/// [`EventsOp`]s, and sequential tiled [`TasksOp`]s.
pub fn lower_mks_to_mkt(ctx: &mut Context, graph: MkgGraphOp) -> Result<GraphOp> {
    let event_plan = verify_scheduled_graph(ctx, graph)?;

    let mkg_entry = graph.get_entry_block(ctx);
    let graph_name = graph.get_symbol_name(ctx);

    // 1. Collect external inputs and outputs from `mkg.graph` to build `mkt.graph` signature.
    let input_vals: Vec<Value> = mkg_entry.deref(ctx).arguments().collect();
    let Some(term) = mkg_entry.deref(ctx).get_terminator(ctx) else {
        return input_err_noloc!(LowerMksErr::MissingGraphOutput);
    };
    let Some(output_op) = Operation::get_op::<OutputOp>(term, ctx) else {
        return input_err_noloc!(LowerMksErr::MissingGraphOutput);
    };
    let output_vals: Vec<Value> = output_op.get_operation().deref(ctx).operands().collect();

    let mut gbuf_arg_tys: Vec<TypeHandle> =
        Vec::with_capacity(input_vals.len() + output_vals.len());
    for &v in input_vals.iter().chain(output_vals.iter()) {
        gbuf_arg_tys.push(tensor_val_to_gbuf_type(ctx, v)?);
    }

    let mkt_graph = GraphOp::new(ctx, graph_name, gbuf_arg_tys)?;
    let mkt_entry = mkt_graph.get_entry_block(ctx);

    // Map every mkg SSA tensor Value -> mkt GBuf Value.
    let mut val_to_gbuf: HashMap<Value, Value> = HashMap::new();
    for (i, &in_v) in input_vals.iter().enumerate() {
        let arg = mkt_entry.deref(ctx).get_argument(i);
        val_to_gbuf.insert(in_v, arg);
    }
    for (j, &out_v) in output_vals.iter().enumerate() {
        let arg = mkt_entry.deref(ctx).get_argument(input_vals.len() + j);
        // Each value lives in one buffer, so a second output buffer for the same
        // value would silently never be written.
        if val_to_gbuf.insert(out_v, arg).is_some() {
            return input_err_noloc!(LowerMksErr::AliasedOutput { index: j });
        }
    }

    // Collect scheduled ops in topological block order & allocate Stage-1 logical HBM
    // buffers for every intermediate result not directly aliased to a graph output.
    let mut scheduled_ops: Vec<Ptr<Operation>> = Vec::new();
    let mkg_ops: Vec<Ptr<Operation>> = mkg_entry.deref(ctx).iter(ctx).collect();
    for op in mkg_ops {
        if is_schedulable_op(ctx, op) {
            scheduled_ops.push(op);
            let num_res = op.deref(ctx).get_num_results();
            for r in 0..num_res {
                let res_val = op.deref(ctx).get_result(r);
                if let Entry::Vacant(e) = val_to_gbuf.entry(res_val) {
                    let gbuf_ty = tensor_val_to_typed_gbuf(ctx, res_val)?;
                    let alloc = AllocaOp::new(ctx, gbuf_ty);
                    alloc.get_operation().insert_at_back(mkt_entry, ctx);
                    e.insert(alloc.get_result_buf(ctx));
                }
            }
        }
    }

    // 2. Materialize exact `mkt.events` ops from `EventPlan`.
    let mut producer_edges: ProducerEdgeMap = HashMap::new();
    let mut consumer_edge: ConsumerEdgeMap = HashMap::new();

    for (edge_idx, edge) in event_plan.edges.iter().enumerate() {
        let mut ev_bounds = Vec::with_capacity(edge.dims.len());
        let mut ev_triggers = Vec::with_capacity(edge.dims.len());
        for d in &edge.dims {
            let b = match d.span {
                EventSpan::WholeDim => BoundExpr::Static(1),
                EventSpan::Tiled(g) => dim_to_bound(&d.extent, g),
            };
            ev_bounds.push(b);
            ev_triggers.push(d.trigger);
        }
        let ev_ty = EventsType::get(ctx, ev_bounds);
        let ev_op = EventsOp::new(ctx, ev_ty, EventTriggerAttr::new(ev_triggers))?;
        ev_op.get_operation().insert_at_back(mkt_entry, ctx);
        let ev_val = ev_op.get_result_events(ctx);

        producer_edges
            .entry((edge.producer, edge.producer_result_idx))
            .or_default()
            .push((edge_idx, ev_val));
        consumer_edge.insert(
            (edge.consumer, edge.consumer_operand_idx),
            (edge_idx, ev_val),
        );
    }

    // 3. Lower each scheduled op to a Stage-A `mkt.tasks`.
    for (k_idx, &op) in scheduled_ops.iter().enumerate() {
        if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            lower_kernel_to_tasks(
                ctx,
                mkt_entry,
                k_idx,
                kernel,
                &val_to_gbuf,
                &event_plan.edges,
                &producer_edges,
                &consumer_edge,
            )?;
        } else {
            lower_structured_op_to_tasks(
                ctx,
                mkt_entry,
                k_idx,
                op,
                &val_to_gbuf,
                &event_plan.edges,
                &producer_edges,
                &consumer_edge,
            )?;
        }
    }

    verify_mkt_graph(ctx, mkt_graph)?;
    Ok(mkt_graph)
}

// =======================================================================
// Per-Kernel Stage-A Lowering
// =======================================================================

#[allow(clippy::too_many_arguments)]
fn lower_kernel_to_tasks(
    ctx: &mut Context,
    mkt_entry: Ptr<BasicBlock>,
    k_idx: usize,
    kernel: KernelOp,
    val_to_gbuf: &HashMap<Value, Value>,
    edges: &[EdgeEventSpec],
    producer_edges: &ProducerEdgeMap,
    consumer_edge: &ConsumerEdgeMap,
) -> Result<()> {
    let k_op = kernel.get_operation();
    let schedule = kernel
        .schedule(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
        .clone();
    if schedule.has_nontrivial_cluster() {
        return input_err_noloc!(LowerMksErr::UnsupportedStructure {
            detail: "multi-CTA cluster schedules are not yet supported in Stage-A mkt lowering",
        });
    }
    let axis_dims = kernel
        .axis_dims(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let in_accesses = kernel
        .get_attr_in_accesses(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
        .accesses()
        .to_vec();
    let out_accesses = kernel
        .get_attr_out_accesses(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
        .accesses()
        .to_vec();

    let num_inputs = k_op.deref(ctx).get_num_operands();
    let num_outputs = k_op.deref(ctx).get_num_results();

    // Grid bounds from `schedule.grid()`.
    let mut grid_bounds = Vec::with_capacity(schedule.grid().len());
    for at in schedule.grid() {
        grid_bounds.push(dim_to_bound(&axis_dims[at.axis.index()], at.tile_size));
    }

    // Collect deduplicated graph-level operands for this TasksOp.
    let mut task_operands: Vec<Value> = Vec::new();
    let mut outer_to_pos: HashMap<Value, usize> = HashMap::new();
    let mut add_operand = |v: Value| {
        if let Entry::Vacant(e) = outer_to_pos.entry(v) {
            let idx = task_operands.len();
            e.insert(idx);
            task_operands.push(v);
        }
    };

    let mut in_gbufs = Vec::with_capacity(num_inputs);
    for i in 0..num_inputs {
        let g = val_to_gbuf[&k_op.deref(ctx).get_operand(i)];
        in_gbufs.push(g);
        add_operand(g);
        if let Some(&(_, ev_val)) = consumer_edge.get(&(k_op, i)) {
            add_operand(ev_val);
        }
    }
    let mut out_gbufs = Vec::with_capacity(num_outputs);
    for r in 0..num_outputs {
        let g = val_to_gbuf[&k_op.deref(ctx).get_result(r)];
        out_gbufs.push(g);
        add_operand(g);
        if let Some(outs) = producer_edges.get(&(k_op, r)) {
            for &(_, ev_val) in outs {
                add_operand(ev_val);
            }
        }
    }

    let task_name = Identifier::try_from(format!("task_{k_idx}")).expect("valid task identifier");
    let task = TasksOp::new(ctx, task_name, task_operands, BoundsAttr::new(grid_bounds))?;
    task.get_operation().insert_at_back(mkt_entry, ctx);
    let tbody = task.get_body_block(ctx);
    let grid_len = schedule.grid().len();

    // Map grid axes -> task coord args, and outer graph values -> task body args.
    let mut axis_coords: HashMap<AxisId, Value> = HashMap::new();
    for (g_idx, at) in schedule.grid().iter().enumerate() {
        let c = tbody.deref(ctx).get_argument(g_idx);
        axis_coords.insert(at.axis, c);
    }
    let task_arg = |ctx: &Context, outer_val: Value| -> Value {
        let pos = outer_to_pos[&outer_val];
        tbody.deref(ctx).get_argument(grid_len + pos)
    };

    // Map mkf kernel body block args -> (input_idx, dtype).
    let k_body = kernel.get_body_block(ctx);
    let k_body_args: Vec<Value> = k_body.deref(ctx).arguments().collect();
    let in_dtypes: Vec<common::DType> = k_op
        .deref(ctx)
        .operands()
        .map(|v| {
            TensorType::of_value(ctx, v)
                .expect("verified tensor")
                .dtype()
        })
        .collect();

    // Emit task-level EventWaits (WaitGranularity::Task) before the stream loop.
    for (i, in_acc) in in_accesses.iter().enumerate().take(num_inputs) {
        if let Some(&(edge_idx, ev_val)) = consumer_edge.get(&(k_op, i)) {
            let edge = &edges[edge_idx];
            if edge.wait_granularity == WaitGranularity::Task {
                let (coords, coord_attr) =
                    build_event_coords(edge, in_acc, &schedule, &axis_coords)?;
                let ev_arg = task_arg(ctx, ev_val);
                let wait = EventWaitOp::new(ctx, ev_arg, coords, coord_attr)?;
                wait.get_operation().insert_at_back(tbody, ctx);
            }
        }
    }

    // Derive sequential Task phases from `dialect-mks`.
    let phases = derive_phases(ctx, kernel, &schedule);
    let mut tiles = FieldTiles::new(ctx, kernel, &in_accesses, &schedule)?;
    let load_input = |ctx: &mut Context,
                      block: Ptr<BasicBlock>,
                      i: usize,
                      coords: &HashMap<AxisId, Value>|
     -> Result<Value> {
        let (coords, offset, shape) = build_tile_offset(&in_accesses[i], &schedule, coords)?;
        let tile_ty = TileType::get(ctx, shape, in_dtypes[i]);
        let gbuf_arg = task_arg(ctx, in_gbufs[i]);
        let ld = LoadTileOp::new(ctx, gbuf_arg, coords, offset, PadFill::Zero, tile_ty)?;
        ld.get_operation().insert_at_back(block, ctx);
        Ok(ld.get_result_tile(ctx))
    };

    match &phases.root {
        PhaseBody::Stream(plan) => {
            let [pass] = plan.passes.as_slice() else {
                return unsupported("only single-pass stream plans are supported");
            };
            let (Some(prologue), Some(pass_ops), Some(epilogue)) = (
                plan.prologue.as_flat(),
                pass.body.as_flat(),
                plan.epilogue.as_flat(),
            ) else {
                return unsupported("nested stream axes are not supported");
            };

            // Inputs that do not depend on the stream step are loaded once, before
            // the loop, so that their transfer overlaps with it.
            for (i, &arg) in k_body_args.iter().enumerate() {
                if !pass.demanded_inputs.contains(&i) && arg.is_used(ctx) {
                    let tile = load_input(ctx, tbody, i, &axis_coords)?;
                    tiles.insert(arg, tile);
                }
            }
            for &op in prologue {
                tiles.lower_elementwise(ctx, tbody, op)?;
            }

            // One accumulator per reduction, in body order.
            let mut reductions: Vec<Value> = Vec::new();
            let mut inits = Vec::new();
            for &op in pass_ops {
                if !is_reduction(ctx, op) {
                    continue;
                }
                let res = op.deref(ctx).get_result(0);
                let acc_ty = tiles.tile_type(ctx, res)?;
                // An accumulator starts from the value its combiner leaves unchanged.
                let init = match combiner(ctx, op) {
                    Combiner::Add => TileZeroOp::new(ctx, acc_ty),
                };
                init.get_operation().insert_at_back(tbody, ctx);
                inits.push(init.get_result_res(ctx));
                reductions.push(res);
            }

            // Stream loop `mkt.for`.
            let stream_tile = match schedule.placement(plan.axis) {
                Some(AxisPlacement::Stream { tile, .. }) => tile,
                _ => return input_err_noloc!(LowerMksErr::MalformedKernel),
            };
            let stream_bound = dim_to_bound(&axis_dims[plan.axis.index()], stream_tile);
            let for_op = ForOp::new(ctx, stream_bound, inits)?;
            for_op.get_operation().insert_at_back(tbody, ctx);

            let fb = for_op.get_body_block(ctx);
            let mut loop_coords = axis_coords.clone();
            loop_coords.insert(plan.axis, for_op.step_coord(ctx));

            // Emit stream-step EventWaits inside the loop before loads.
            for &in_idx in &pass.demanded_inputs {
                if let Some(&(edge_idx, ev_val)) = consumer_edge.get(&(k_op, in_idx)) {
                    let edge = &edges[edge_idx];
                    if edge.wait_granularity == WaitGranularity::StreamStep {
                        let (coords, coord_attr) = build_event_coords(
                            edge,
                            &in_accesses[in_idx],
                            &schedule,
                            &loop_coords,
                        )?;
                        let ev_arg = task_arg(ctx, ev_val);
                        let wait = EventWaitOp::new(ctx, ev_arg, coords, coord_attr)?;
                        wait.get_operation().insert_at_back(fb, ctx);
                    }
                }
            }
            for &in_idx in &pass.demanded_inputs {
                let tile = load_input(ctx, fb, in_idx, &loop_coords)?;
                tiles.insert(k_body_args[in_idx], tile);
            }

            let mut next = Vec::with_capacity(reductions.len());
            for &op in pass_ops {
                if is_reduction(ctx, op) {
                    let acc = fb.deref(ctx).get_argument(1 + next.len());
                    next.push(tiles.lower_reduction(ctx, fb, op, acc)?);
                } else {
                    tiles.lower_elementwise(ctx, fb, op)?;
                }
            }
            YieldOp::new(ctx, next)
                .get_operation()
                .insert_at_back(fb, ctx);

            for (i, &res) in reductions.iter().enumerate() {
                let total = for_op.get_operation().deref(ctx).get_result(i);
                tiles.insert(res, total);
            }
            for &op in epilogue {
                tiles.lower_elementwise(ctx, tbody, op)?;
            }
        }
        PhaseBody::Flat(ops) => {
            // Standalone non-stream kernel (e.g. elementwise with `stream = []`).
            for (i, &arg) in k_body_args.iter().enumerate() {
                let tile = load_input(ctx, tbody, i, &axis_coords)?;
                tiles.insert(arg, tile);
            }
            for &op in ops {
                tiles.lower_elementwise(ctx, tbody, op)?;
            }
        }
    }

    // Store yielded outputs and signal outgoing Events.
    let yield_op = kernel
        .yield_op(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let yielded_vals: Vec<Value> = yield_op.get_operation().deref(ctx).operands().collect();
    for (out_idx, &y_field) in yielded_vals.iter().enumerate() {
        let tile = tiles.get(ctx, tbody, y_field, &out_accesses[out_idx].axis_ids())?;
        let (coords, offset, _) =
            build_tile_offset(&out_accesses[out_idx], &schedule, &axis_coords)?;
        let out_gbuf = task_arg(ctx, out_gbufs[out_idx]);
        let st = StoreTileOp::new(ctx, tile, out_gbuf, coords, offset)?;
        st.get_operation().insert_at_back(tbody, ctx);
    }
    // Signal only after every store: an Event says "this Task is done".
    for (out_idx, out_access) in out_accesses.iter().enumerate() {
        if let Some(outs) = producer_edges.get(&(k_op, out_idx)) {
            for &(edge_idx, ev_val) in outs {
                let edge = &edges[edge_idx];
                let (ev_coords, ev_coord_attr) =
                    build_event_coords(edge, out_access, &schedule, &axis_coords)?;
                let ev_arg = task_arg(ctx, ev_val);
                let sig = EventSignalOp::new(ctx, ev_arg, ev_coords, ev_coord_attr)?;
                sig.get_operation().insert_at_back(tbody, ctx);
            }
        }
    }

    YieldOp::new(ctx, vec![])
        .get_operation()
        .insert_at_back(tbody, ctx);
    Ok(())
}

/// Lowers a scheduled structured op (`mkg.gather`, `mkg.attention`, or `mkg.argmax`)
/// into a Stage-A `mkt.tasks` op with exact Event waits and signals.
#[allow(clippy::too_many_arguments)]
fn lower_structured_op_to_tasks(
    ctx: &mut Context,
    mkt_entry: Ptr<BasicBlock>,
    k_idx: usize,
    op: Ptr<Operation>,
    val_to_gbuf: &HashMap<Value, Value>,
    edges: &[EdgeEventSpec],
    producer_edges: &ProducerEdgeMap,
    consumer_edge: &ConsumerEdgeMap,
) -> Result<()> {
    let schedule = op_schedule(ctx, op)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let num_inputs = op.deref(ctx).get_num_operands();
    let res_val = op.deref(ctx).get_result(0);
    let out_shape = TensorType::of_value(ctx, res_val)?.shape().to_vec();

    // Grid bounds from `schedule.grid()` matched against `out_shape`.
    let mut grid_bounds = Vec::with_capacity(schedule.grid().len());
    for (dim_idx, at) in schedule.grid().iter().enumerate() {
        grid_bounds.push(dim_to_bound(&out_shape[dim_idx], at.tile_size));
    }
    let tile_m = schedule.grid()[0].tile_size;

    // Collect deduplicated graph-level operands for this TasksOp.
    let mut task_operands: Vec<Value> = Vec::new();
    let mut outer_to_pos: HashMap<Value, usize> = HashMap::new();
    let mut add_operand = |v: Value| {
        if let Entry::Vacant(e) = outer_to_pos.entry(v) {
            let idx = task_operands.len();
            e.insert(idx);
            task_operands.push(v);
        }
    };

    let mut in_gbufs = Vec::with_capacity(num_inputs);
    for i in 0..num_inputs {
        let g = val_to_gbuf[&op.deref(ctx).get_operand(i)];
        in_gbufs.push(g);
        add_operand(g);
        if let Some(&(_, ev_val)) = consumer_edge.get(&(op, i)) {
            add_operand(ev_val);
        }
    }
    let out_gbuf = val_to_gbuf[&res_val];
    add_operand(out_gbuf);
    if let Some(outs) = producer_edges.get(&(op, 0)) {
        for &(_, ev_val) in outs {
            add_operand(ev_val);
        }
    }

    let task_name = Identifier::try_from(format!("task_{k_idx}")).expect("valid task identifier");
    let task = TasksOp::new(ctx, task_name, task_operands, BoundsAttr::new(grid_bounds))?;
    task.get_operation().insert_at_back(mkt_entry, ctx);
    let tbody = task.get_body_block(ctx);
    let grid_len = schedule.grid().len();

    let mut axis_coords: HashMap<AxisId, Value> = HashMap::new();
    for (g_idx, at) in schedule.grid().iter().enumerate() {
        let c = tbody.deref(ctx).get_argument(g_idx);
        axis_coords.insert(at.axis, c);
    }
    let task_arg = |ctx: &Context, outer_val: Value| -> Value {
        let pos = outer_to_pos[&outer_val];
        tbody.deref(ctx).get_argument(grid_len + pos)
    };

    // Helper: build EventCoordAttr from a DimAccessPattern slice (for waits and signals).
    let emit_event_op = |ctx: &mut Context,
                         edge: &EdgeEventSpec,
                         ev_val: Value,
                         accesses: &[Option<AxisId>],
                         is_wait: bool|
     -> Result<()> {
        let mut coords = Vec::new();
        let mut entries = Vec::with_capacity(edge.dims.len());
        for (dim_spec, &axis_opt) in edge.dims.iter().zip(accesses) {
            match dim_spec.span {
                EventSpan::WholeDim => entries.push(EventCoordEntry::Zero),
                EventSpan::Tiled(span) => match axis_opt {
                    None => entries.push(EventCoordEntry::Zero),
                    Some(ax) => {
                        let &c = axis_coords.get(&ax).ok_or_else(|| {
                            pliron::input_error_noloc!(LowerMksErr::UnmappedAxis { axis: ax })
                        })?;
                        let tile = schedule
                            .placement(ax)
                            .ok_or_else(|| {
                                pliron::input_error_noloc!(LowerMksErr::MalformedKernel)
                            })?
                            .tile();
                        let arg_idx = coords.len();
                        coords.push(c);
                        entries.push(EventCoordEntry::Div {
                            arg_idx,
                            divisor: span / tile,
                        });
                    }
                },
            }
        }
        let ev_arg = task_arg(ctx, ev_val);
        let coord_attr = EventCoordAttr::new(entries);
        if is_wait {
            EventWaitOp::new(ctx, ev_arg, coords, coord_attr)?
                .get_operation()
                .insert_at_back(tbody, ctx);
        } else {
            EventSignalOp::new(ctx, ev_arg, coords, coord_attr)?
                .get_operation()
                .insert_at_back(tbody, ctx);
        }
        Ok(())
    };

    // Emit incoming EventWaits.
    let op_dyn = Operation::get_op_dyn(op, ctx);
    let structured = op_cast::<dyn StructuredOpInterface>(&*op_dyn)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let reads: Vec<Vec<DimRead>> = (0..num_inputs)
        .map(|i| structured.operand_reads(ctx, i))
        .collect();
    for (i, reads) in reads.iter().enumerate() {
        if let Some(&(edge_idx, ev_val)) = consumer_edge.get(&(op, i)) {
            let edge = &edges[edge_idx];
            let accesses: Vec<Option<AxisId>> = reads
                .iter()
                .map(|read| match *read {
                    DimRead::Whole => None,
                    DimRead::Axis(axis) => Some(schedule.grid()[axis].axis),
                })
                .collect();
            emit_event_op(ctx, edge, ev_val, &accesses, true)?;
        }
    }

    // Emit the structured body op.
    let b_coord = tbody.deref(ctx).get_argument(0);
    if Operation::is_op::<GatherOp>(op, ctx) {
        let g = GatherRowsOp::new(
            ctx,
            task_arg(ctx, in_gbufs[0]),
            task_arg(ctx, in_gbufs[1]),
            task_arg(ctx, out_gbuf),
            b_coord,
            tile_m,
        )?;
        g.get_operation().insert_at_back(tbody, ctx);
    } else if let Some(attn) = Operation::get_op::<AttentionOp>(op, ctx) {
        let cfg = attn.config(ctx);
        let hkv_coord = tbody.deref(ctx).get_argument(1);
        let qk_norm = attn
            .has_qk_norm(ctx)
            .then(|| (task_arg(ctx, in_gbufs[6]), task_arg(ctx, in_gbufs[7])));
        let a = DecodeAttnOp::new(
            ctx,
            task_arg(ctx, in_gbufs[0]),
            task_arg(ctx, in_gbufs[1]),
            task_arg(ctx, in_gbufs[2]),
            task_arg(ctx, in_gbufs[3]),
            task_arg(ctx, in_gbufs[4]),
            task_arg(ctx, in_gbufs[5]),
            task_arg(ctx, out_gbuf),
            b_coord,
            hkv_coord,
            qk_norm,
            tile_m,
            cfg,
        )?;
        a.get_operation().insert_at_back(tbody, ctx);
    } else if Operation::is_op::<ArgmaxOp>(op, ctx) {
        let am = ArgmaxRowsOp::new(
            ctx,
            task_arg(ctx, in_gbufs[0]),
            task_arg(ctx, out_gbuf),
            b_coord,
            tile_m,
        )?;
        am.get_operation().insert_at_back(tbody, ctx);
    } else {
        let op_name = Operation::get_opid(op, ctx).to_string();
        return input_err_noloc!(LowerMksErr::UnsupportedOp { op_name });
    }

    // Emit outgoing EventSignals.
    let out_accesses: Vec<Option<AxisId>> =
        schedule.grid().iter().map(|at| Some(at.axis)).collect();
    if let Some(outs) = producer_edges.get(&(op, 0)) {
        for &(edge_idx, ev_val) in outs {
            emit_event_op(ctx, &edges[edge_idx], ev_val, &out_accesses, false)?;
        }
    }

    YieldOp::new(ctx, vec![])
        .get_operation()
        .insert_at_back(tbody, ctx);
    Ok(())
}

// =======================================================================
// Helpers
// =======================================================================

fn unsupported<T>(detail: &'static str) -> Result<T> {
    input_err_noloc!(LowerMksErr::UnsupportedStructure { detail })
}

fn is_reduction(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_cast::<dyn ReduceOpInterface>(&*Operation::get_op_dyn(op, ctx)).is_some()
}

/// How the reduction `op` combines elements. A contraction sums its products.
fn combiner(ctx: &Context, op: Ptr<Operation>) -> Combiner {
    Operation::get_op::<ReduceOp>(op, ctx).map_or(Combiner::Add, |r| r.combiner(ctx))
}

/// The tile that holds each `mkf.field` of one kernel body.
///
/// A field knows which axes it has but not their order; a tile is an array, so
/// it needs one. The order is fixed here for every field up front: inputs take
/// it from their access map and results from their operands.
struct FieldTiles<'a> {
    schedule: &'a ScheduleAttr,
    axes: HashMap<Value, Vec<AxisId>>,
    tiles: HashMap<Value, Value>,
    /// Constants become tiles only where they are used, in the shape needed.
    consts: HashMap<Value, f64>,
}

impl<'a> FieldTiles<'a> {
    fn new(
        ctx: &Context,
        kernel: KernelOp,
        in_accesses: &[AccessMap],
        schedule: &'a ScheduleAttr,
    ) -> Result<Self> {
        let body = kernel.get_body_block(ctx);
        let mut axes: HashMap<Value, Vec<AxisId>> = body
            .deref(ctx)
            .arguments()
            .zip(in_accesses.iter().map(AccessMap::axis_ids))
            .collect();
        let mut consts = HashMap::new();
        for op in body.iter(ctx) {
            let op_ref = op.deref(ctx);
            if op_ref.get_num_results() != 1 {
                continue;
            }
            let res = op_ref.get_result(0);
            let operands: Vec<&[AxisId]> = op_ref.operands().map(|v| &axes[&v][..]).collect();
            let order = if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
                // `mkt.mma` multiplies [M, K] by [K, N]; a transposed operand would
                // have the right tile shape and the wrong contents.
                let reduced = c.reduced_axes(ctx).unwrap_or_default();
                match (operands[0], operands[1]) {
                    (&[m, k], &[k2, n])
                        if k == k2 && m != n && reduced == AxisSet::singleton(k) =>
                    {
                        vec![m, n]
                    }
                    _ => {
                        return unsupported(
                            "contraction operands must be laid out as [M, K] x [K, N] -> [M, N]",
                        );
                    }
                }
            } else {
                if let Some(c) = Operation::get_op::<ConstOp>(op, ctx) {
                    consts.insert(res, c.value(ctx));
                }
                let wanted = FieldType::of_value(ctx, res)?.axes();
                // Keep the order of an operand that has every axis of the result.
                match operands
                    .iter()
                    .find(|o| wanted.iter().all(|a| o.contains(&a)))
                {
                    Some(o) => o.iter().copied().filter(|&a| wanted.contains(a)).collect(),
                    None => wanted.iter().collect(),
                }
            };
            axes.insert(res, order);
        }
        Ok(Self {
            schedule,
            axes,
            tiles: HashMap::new(),
            consts,
        })
    }

    fn insert(&mut self, field: Value, tile: Value) {
        self.tiles.insert(field, tile);
    }

    fn shape(&self, axes: &[AxisId]) -> Result<Vec<i64>> {
        axes.iter()
            .map(|&a| match self.schedule.placement(a) {
                Some(p) => Ok(p.tile()),
                None => input_err_noloc!(LowerMksErr::UnmappedAxis { axis: a }),
            })
            .collect()
    }

    fn tile_type(&self, ctx: &Context, field: Value) -> Result<TypedHandle<TileType>> {
        let dtype = FieldType::of_value(ctx, field)?.dtype();
        Ok(TileType::get(ctx, self.shape(&self.axes[&field])?, dtype))
    }

    /// `field` as a tile with exactly the dimensions `axes`, inserting a
    /// constant or broadcast into `block` if needed.
    fn get(
        &self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        field: Value,
        axes: &[AxisId],
    ) -> Result<Value> {
        let shape = self.shape(axes)?;
        if let Some(&value) = self.consts.get(&field) {
            let dtype = FieldType::of_value(ctx, field)?.dtype();
            let op = TileConstOp::new(ctx, value, shape, dtype)?;
            op.get_operation().insert_at_back(block, ctx);
            return Ok(op.get_result_res(ctx));
        }
        let tile = self.tiles[&field];
        let from = &self.axes[&field];
        if from == axes {
            return Ok(tile);
        }
        let dims = from
            .iter()
            .map(|a| axes.iter().position(|b| a == b))
            .collect::<Option<Vec<_>>>();
        let Some(dims) = dims else {
            return unsupported("a tile has an axis that its user does not have");
        };
        let op = TileBroadcastOp::new(ctx, tile, shape, dims)?;
        op.get_operation().insert_at_back(block, ctx);
        Ok(op.get_result_res(ctx))
    }

    fn lower_elementwise(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        op: Ptr<Operation>,
    ) -> Result<()> {
        if Operation::is_op::<ConstOp>(op, ctx) {
            return Ok(());
        }
        let res = op.deref(ctx).get_result(0);
        let axes = self.axes[&res].clone();
        let fields: Vec<Value> = op.deref(ctx).operands().collect();
        let args = fields
            .iter()
            .map(|&f| self.get(ctx, block, f, &axes))
            .collect::<Result<Vec<_>>>()?;

        let tile_op = if Operation::is_op::<CastOp>(op, ctx) {
            let dtype = FieldType::of_value(ctx, res)?.dtype();
            TileCastOp::new(ctx, args[0], dtype)?.get_operation()
        } else if Operation::is_op::<ReluOp>(op, ctx) {
            TileReluOp::new(ctx, args[0])?.get_operation()
        } else if Operation::is_op::<SiluOp>(op, ctx) {
            TileSiluOp::new(ctx, args[0])?.get_operation()
        } else if Operation::is_op::<RsqrtOp>(op, ctx) {
            TileRsqrtOp::new(ctx, args[0])?.get_operation()
        } else if Operation::is_op::<AddOp>(op, ctx) {
            TileAddOp::new(ctx, args[0], args[1])?.get_operation()
        } else if Operation::is_op::<MulOp>(op, ctx) {
            TileMulOp::new(ctx, args[0], args[1])?.get_operation()
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerMksErr::UnsupportedOp { op_name });
        };
        tile_op.insert_at_back(block, ctx);
        let tile = tile_op.deref(ctx).get_result(0);
        self.insert(res, tile);
        Ok(())
    }

    /// One step of a streamed reduction. Returns the updated accumulator.
    fn lower_reduction(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        op: Ptr<Operation>,
        acc: Value,
    ) -> Result<Value> {
        let tile_op = if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
            let [l, r] = [c.get_operand_lhs(ctx), c.get_operand_rhs(ctx)].map(|v| self.tiles[&v]);
            MmaOp::new(ctx, l, r, acc)?.get_operation()
        } else if let Some(r) = Operation::get_op::<ReduceOp>(op, ctx) {
            let input = r.get_operand_input(ctx);
            let reduced = r.reduced_axes(ctx).unwrap_or_default();
            let axes = self.axes[&input].clone();
            let dims = (0..axes.len())
                .filter(|&d| reduced.contains(axes[d]))
                .collect();
            let tile = self.get(ctx, block, input, &axes)?;
            TileReduceOp::new(ctx, r.combiner(ctx), tile, acc, dims)?.get_operation()
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerMksErr::UnsupportedOp { op_name });
        };
        tile_op.insert_at_back(block, ctx);
        Ok(tile_op.deref(ctx).get_result(0))
    }
}

fn tensor_val_to_typed_gbuf(ctx: &Context, val: Value) -> Result<TypedHandle<GBufferType>> {
    let t = TensorType::of_value(ctx, val)?;
    let shape = t.shape().to_vec();
    let dtype = t.dtype();
    let device = t.device();
    drop(t);
    Ok(GBufferType::get(ctx, shape, dtype, device))
}

fn tensor_val_to_gbuf_type(ctx: &Context, val: Value) -> Result<TypeHandle> {
    Ok(tensor_val_to_typed_gbuf(ctx, val)?.into())
}

fn dim_to_bound(dim: &Dim, tile: i64) -> BoundExpr {
    match dim {
        Dim::Static(n) => BoundExpr::Static((*n + tile - 1) / tile),
        Dim::Symbolic(sym) => BoundExpr::CdivSym {
            sym: sym.clone(),
            tile,
        },
    }
}

fn build_tile_offset(
    map: &AccessMap,
    schedule: &ScheduleAttr,
    coords_by_axis: &HashMap<AxisId, Value>,
) -> Result<(Vec<Value>, TileOffsetAttr, Vec<i64>)> {
    let mut coords = Vec::new();
    let mut entries = Vec::with_capacity(map.entries().len());
    let mut shape = Vec::new();

    for &e in map.entries() {
        match e {
            AccessEntry::PinnedZero => entries.push(TileOffsetEntry::Zero),
            AccessEntry::Axis(ax) => {
                let &c = coords_by_axis.get(&ax).ok_or_else(|| {
                    pliron::input_error_noloc!(LowerMksErr::UnmappedAxis { axis: ax })
                })?;
                let stride = schedule
                    .placement(ax)
                    .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
                    .tile();
                let arg_idx = coords.len();
                coords.push(c);
                entries.push(TileOffsetEntry::Scaled { arg_idx, stride });
                shape.push(stride);
            }
        }
    }
    Ok((coords, TileOffsetAttr::new(entries), shape))
}

fn build_event_coords(
    edge: &EdgeEventSpec,
    map: &AccessMap,
    schedule: &ScheduleAttr,
    coords_by_axis: &HashMap<AxisId, Value>,
) -> Result<(Vec<Value>, EventCoordAttr)> {
    let mut coords = Vec::new();
    let mut entries = Vec::with_capacity(edge.dims.len());

    for (dim_spec, &acc_entry) in edge.dims.iter().zip(map.entries()) {
        match dim_spec.span {
            EventSpan::WholeDim => entries.push(EventCoordEntry::Zero),
            EventSpan::Tiled(span) => match acc_entry {
                AccessEntry::PinnedZero => entries.push(EventCoordEntry::Zero),
                AccessEntry::Axis(ax) => {
                    let &c = coords_by_axis.get(&ax).ok_or_else(|| {
                        pliron::input_error_noloc!(LowerMksErr::UnmappedAxis { axis: ax })
                    })?;
                    let tile = schedule
                        .placement(ax)
                        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
                        .tile();
                    debug_assert!(span % tile == 0);
                    let arg_idx = coords.len();
                    coords.push(c);
                    entries.push(EventCoordEntry::Div {
                        arg_idx,
                        divisor: span / tile,
                    });
                }
            },
        }
    }
    Ok((coords, EventCoordAttr::new(entries)))
}

#[cfg(test)]
mod tests {
    use common::{DType, test::parse_type};
    use dialect_mkf::passes::{LowerOptions, fuse_graph, lower_graph};
    use dialect_mkg::ops::{GraphOp as MkgGraphOp, MatmulOp};
    use dialect_mks::{DimTriggerCount, ScheduleConfig, passes::schedule_graph};
    use pliron::{
        context::Context, ident, op::Op, parsable::parse_from_str, printable::Printable,
        result::ExpectOk,
    };
    use rstest::rstest;

    use super::*;
    use crate::verify::{is_task_warp_specialized, verify_mkt_graph};

    /// Verifies Stage-A lowering (`lower_mks_to_mkt`) under both `stream_step`
    /// and `task` wait modes: intermediate HBM allocation, cross-SM Event
    /// bounds/triggers, unspecialized Task families, and print/parse/verify
    /// round-trip.
    #[rstest]
    #[case::stream_step(true, vec![DimTriggerCount::Uniform(1), DimTriggerCount::Uniform(1)], BoundExpr::Static(32))]
    #[case::task_wait(false, vec![DimTriggerCount::Uniform(1), DimTriggerCount::Uniform(32)], BoundExpr::Static(1))]
    fn lower_mks_to_mkt_emits_and_roundtrips_stage_a(
        #[case] enable_stream_step_wait: bool,
        #[case] expected_triggers: Vec<DimTriggerCount>,
        #[case] expected_ev_dim1: BoundExpr,
    ) {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let g = MkgGraphOp::new(ctx, ident!("two_mm"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
        let entry = g.get_entry_block(ctx);
        let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

        let mm1 = MatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
        mm1.get_operation().insert_at_back(entry, ctx);
        let mm2 = MatmulOp::new(ctx, mm1.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
        mm2.get_operation().insert_at_back(entry, ctx);
        g.set_output(ctx, vec![mm2.get_result_res(ctx)])
            .expect_ok(ctx);

        lower_graph(ctx, g, &LowerOptions::default()).expect_ok(ctx);
        let cfg = ScheduleConfig {
            enable_stream_step_wait,
            ..ScheduleConfig::default()
        };
        schedule_graph(ctx, g, &cfg).expect_ok(ctx);

        let stage_a = lower_mks_to_mkt(ctx, g).expect_ok(ctx);
        verify_mkt_graph(ctx, stage_a).expect_ok(ctx);

        let printed = stage_a.get_operation().disp(ctx).to_string();
        let parsed_op = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
        let parsed = Operation::get_op::<GraphOp>(parsed_op, ctx).expect("mkt.graph");
        verify_mkt_graph(ctx, parsed).expect_ok(ctx);

        let entry_a = parsed.get_entry_block(ctx);
        let allocs: Vec<AllocaOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<AllocaOp>(op, ctx))
            .collect();
        let events: Vec<EventsOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<EventsOp>(op, ctx))
            .collect();
        let tasks: Vec<TasksOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<TasksOp>(op, ctx))
            .collect();
        assert_eq!(allocs.len(), 1);
        assert_eq!(events.len(), 1);
        assert_eq!(tasks.len(), 2);
        assert!(tasks.iter().all(|&t| !is_task_warp_specialized(ctx, t)));

        let triggers = events[0]
            .get_attr_triggers(ctx)
            .unwrap()
            .triggers()
            .to_vec();
        assert_eq!(triggers, expected_triggers);
        let ev_ty = EventsType::of_value(ctx, events[0].get_result_events(ctx)).unwrap();
        assert_eq!(
            ev_ty.bounds(),
            &[BoundExpr::cdiv_sym("B", 128), expected_ev_dim1]
        );
    }

    /// Catches silently dropping a non-trivial `cluster` clause during Stage-A
    /// lowering before multi-CTA cluster lowering is implemented in `mkt`.
    #[test]
    fn lower_mks_to_mkt_rejects_nontrivial_cluster_schedule() {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let g = MkgGraphOp::new(ctx, ident!("clustered"), vec![x_ty, w_ty]).expect_ok(ctx);
        let entry = g.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));
        let mm = MatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        g.set_output(ctx, vec![mm.get_result_res(ctx)])
            .expect_ok(ctx);

        lower_graph(ctx, g, &LowerOptions::default()).expect_ok(ctx);
        fuse_graph(ctx, g).expect_ok(ctx);
        let cfg = ScheduleConfig {
            tile_m: 256,
            tile_n: 256,
            tile_k: 64,
            cluster_m: 2,
            ..ScheduleConfig::default()
        };
        schedule_graph(ctx, g, &cfg).expect_ok(ctx);

        let err = lower_mks_to_mkt(ctx, g).expect_err("should reject non-trivial cluster");
        assert!(matches!(
            err.err.downcast_ref::<LowerMksErr>(),
            Some(LowerMksErr::UnsupportedStructure { .. })
        ));
    }

    /// Catches giving one value two buffers: only one would ever be written, and the
    /// caller would read garbage from the other.
    #[rstest]
    #[case::repeated_output(|res, _| vec![res, res])]
    #[case::passthrough_input(|res, x| vec![res, x])]
    fn lower_mks_to_mkt_rejects_aliased_outputs(#[case] outputs: fn(Value, Value) -> Vec<Value>) {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let g = MkgGraphOp::new(ctx, ident!("aliased"), vec![x_ty, w_ty]).expect_ok(ctx);
        let entry = g.get_entry_block(ctx);
        let [x, w] = [0, 1].map(|i| entry.deref(ctx).get_argument(i));
        let mm = MatmulOp::new(ctx, x, w, DType::F16).expect_ok(ctx);
        mm.get_operation().insert_at_back(entry, ctx);
        g.set_output(ctx, outputs(mm.get_result_res(ctx), x))
            .expect_ok(ctx);

        lower_graph(ctx, g, &LowerOptions::default()).expect_ok(ctx);
        fuse_graph(ctx, g).expect_ok(ctx);
        schedule_graph(ctx, g, &ScheduleConfig::default()).expect_ok(ctx);

        let err = lower_mks_to_mkt(ctx, g).expect_err("should reject aliased outputs");
        assert!(matches!(
            err.err.downcast_ref::<LowerMksErr>(),
            Some(LowerMksErr::AliasedOutput { index: 1 })
        ));
    }
}
