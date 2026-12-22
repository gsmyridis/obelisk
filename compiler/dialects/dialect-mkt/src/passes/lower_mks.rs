//! Stage A lowering: scheduled `mkg.graph` (`mkf.kernel` + `#mks.schedule`) →
//! unspecialized `mkt.graph` (logical HBM buffers, exact cross-SM Events, and
//! sequential tiled `mkt.task_family` bodies).
//!
//! Zero raising (Design Criterion 1): consumes `dialect-mks`'s verified
//! [`EventPlan`] and demand-driven [`KernelPhases`] directly without
//! rediscovering tile footprints, stream phases, or trigger counts.

use std::collections::{HashMap, hash_map::Entry};

type EdgeRef = (usize, Value);
type ProducerEdgeMap = HashMap<(Ptr<Operation>, usize), Vec<EdgeRef>>;
type ConsumerEdgeMap = HashMap<(Ptr<Operation>, usize), EdgeRef>;

use common::{Dim, TypeExt};
use dialect_mkf::{
    access::{AccessEntry, AccessMap},
    axis::AxisId,
    ops::{
        contract::ContractOp,
        elementwise::{cast::CastOp, relu::ReluOp},
        kernel::KernelOp,
    },
    types::FieldType,
};
use dialect_mkg::{
    ops::{GraphOp, OutputOp},
    types::TensorType,
};
use dialect_mks::{
    AxisPlacement, DimTriggerFactor, EdgeEventSpec, EventSpan, PhaseBody, WaitGranularity,
    attributes::KernelScheduleExt, derive_phases, verify_scheduled_graph,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    identifier::Identifier,
    input_err_noloc,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::TypeHandle,
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{
        BoundExpr, BoundsAttr, DimTrigger, EventCoordAttr, EventCoordEntry, EventTriggerAttr,
        OobFill, TileOffsetAttr, TileOffsetEntry,
    },
    ops::{
        AllocaOp, EventFamilyOp, EventSignalOp, EventWaitOp, ForOp, LoadTileOp, MktGraphOp, MmaOp,
        StoreTileOp, TaskFamilyOp, TileCastOp, TileReluOp, TileZeroOp, YieldOp,
    },
    types::{EventType, GBufferType, TileType},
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
/// [`MktGraphOp`] with 1-to-1 logical HBM buffers, exact cross-SM
/// [`EventFamilyOp`]s, and sequential tiled [`TaskFamilyOp`]s.
pub fn lower_mks_to_mkt(ctx: &mut Context, graph: GraphOp) -> Result<MktGraphOp> {
    let event_plan = verify_scheduled_graph(ctx, graph)?;

    let mkg_entry = graph.get_entry_block(ctx);
    let graph_name = graph.get_symbol_name(ctx);

    // 1. Collect external inputs and outputs from `mkg.graph` to build `mkt.graph` signature.
    let input_vals: Vec<Value> = {
        let b = mkg_entry.deref(ctx);
        (0..b.get_num_arguments())
            .map(|i| b.get_argument(i))
            .collect()
    };
    let Some(term) = mkg_entry.deref(ctx).get_terminator(ctx) else {
        return input_err_noloc!(LowerMksErr::MissingGraphOutput);
    };
    let Some(output_op) = Operation::get_op::<OutputOp>(term, ctx) else {
        return input_err_noloc!(LowerMksErr::MissingGraphOutput);
    };
    let output_vals: Vec<Value> = {
        let op_ref = output_op.get_operation().deref(ctx);
        (0..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    };

    let mut gbuf_arg_tys: Vec<TypeHandle> =
        Vec::with_capacity(input_vals.len() + output_vals.len());
    for &v in input_vals.iter().chain(output_vals.iter()) {
        gbuf_arg_tys.push(tensor_val_to_gbuf_type(ctx, v)?);
    }

    let mkt_graph = MktGraphOp::new(ctx, graph_name, gbuf_arg_tys)?;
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

    // Collect kernels in topological block order & allocate Stage-1 logical HBM buffers
    // for every intermediate kernel result not directly aliased to a graph output.
    let mut kernels: Vec<KernelOp> = Vec::new();
    let mkg_ops: Vec<Ptr<Operation>> = mkg_entry.deref(ctx).iter(ctx).collect();
    for op in mkg_ops {
        if let Some(kernel) = Operation::get_op::<KernelOp>(op, ctx) {
            kernels.push(kernel);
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

    // 2. Materialize exact `mkt.event_family` ops from `EventPlan`.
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
            let t = match d.trigger {
                DimTriggerFactor::Uniform(u) => DimTrigger::Uniform(u),
                DimTriggerFactor::WithTail { interior, tail } => {
                    DimTrigger::WithTail { interior, tail }
                }
            };
            ev_bounds.push(b);
            ev_triggers.push(t);
        }
        let ev_ty = EventType::get(ctx, ev_bounds);
        let ev_op = EventFamilyOp::new(ctx, ev_ty, EventTriggerAttr::new(ev_triggers))?;
        ev_op.get_operation().insert_at_back(mkt_entry, ctx);
        let ev_val = ev_op.get_result_event(ctx);

        producer_edges
            .entry((edge.producer, edge.producer_result_idx))
            .or_default()
            .push((edge_idx, ev_val));
        consumer_edge.insert(
            (edge.consumer, edge.consumer_operand_idx),
            (edge_idx, ev_val),
        );
    }

    // 3. Lower each scheduled `mkf.kernel` to a Stage-A `mkt.task_family`.
    for (k_idx, &kernel) in kernels.iter().enumerate() {
        lower_kernel_to_task_family(
            ctx,
            mkt_entry,
            k_idx,
            kernel,
            &val_to_gbuf,
            &event_plan.edges,
            &producer_edges,
            &consumer_edge,
        )?;
    }

    verify_mkt_graph(ctx, mkt_graph)?;
    Ok(mkt_graph)
}

// =======================================================================
// Per-Kernel Stage-A Lowering
// =======================================================================

#[allow(clippy::too_many_arguments)]
fn lower_kernel_to_task_family(
    ctx: &mut Context,
    mkt_entry: Ptr<pliron::basic_block::BasicBlock>,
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

    // Collect deduplicated graph-level operands for this TaskFamilyOp.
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
    let task = TaskFamilyOp::new(ctx, task_name, task_operands, BoundsAttr::new(grid_bounds))?;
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
    let k_body_args: Vec<Value> = {
        let b = k_body.deref(ctx);
        (0..b.get_num_arguments())
            .map(|i| b.get_argument(i))
            .collect()
    };
    let in_dtypes: Vec<common::DType> = (0..num_inputs)
        .map(|i| {
            let v = k_op.deref(ctx).get_operand(i);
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
    let mut field_to_tile: HashMap<Value, Value> = HashMap::new();

    match &phases.root {
        PhaseBody::Stream(plan) => {
            if !plan.prologue.is_empty() || plan.passes.len() != 1 {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "only single-pass stream plans without prologue are supported",
                });
            }
            let pass = &plan.passes[0];
            let Some(pass_ops) = pass.body.as_flat() else {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "nested stream axes are not supported",
                });
            };
            let Some(epilogue_ops) = plan.epilogue.as_flat() else {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "nested stream epilogue is not supported",
                });
            };

            // Find the contraction op inside the stream pass.
            let mut contract_op: Option<ContractOp> = None;
            for &op in pass_ops {
                if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
                    if contract_op.is_some() {
                        return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                            detail: "multiple contractions in one stream pass are not supported",
                        });
                    }
                    contract_op = Some(c);
                }
            }
            let Some(contract) = contract_op else {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "stream pass must contain an mkf.contract op",
                });
            };

            // Compute accumulator tile shape directly from lhs/rhs input access maps.
            let c_lhs = contract.get_operand_lhs(ctx);
            let c_rhs = contract.get_operand_rhs(ctx);
            let c_res = contract.get_result_res(ctx);
            let acc_dtype = FieldType::of_value(ctx, c_res)?.dtype();

            let lhs_in_idx = k_body_args
                .iter()
                .position(|&a| a == c_lhs)
                .ok_or_else(|| {
                    pliron::input_error_noloc!(LowerMksErr::UnsupportedStructure {
                        detail: "contract lhs must be a direct streamed kernel input",
                    })
                })?;
            let rhs_in_idx = k_body_args
                .iter()
                .position(|&a| a == c_rhs)
                .ok_or_else(|| {
                    pliron::input_error_noloc!(LowerMksErr::UnsupportedStructure {
                        detail: "contract rhs must be a direct streamed kernel input",
                    })
                })?;

            let lhs_shape = access_tile_shape(&in_accesses[lhs_in_idx], &schedule)?;
            let rhs_shape = access_tile_shape(&in_accesses[rhs_in_idx], &schedule)?;
            if lhs_shape.len() != 2 || rhs_shape.len() != 2 {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "lowering expects 2D contraction tiles",
                });
            }
            // `mkt.mma` multiplies [M, K] by [K, N]; a transposed operand would have
            // the right tile shape and the wrong contents.
            let (lhs_axes, rhs_axes) = (
                tiled_axes(&in_accesses[lhs_in_idx]),
                tiled_axes(&in_accesses[rhs_in_idx]),
            );
            let k_axis = plan.axis;
            let out_axes = [lhs_axes[0], rhs_axes[1]];
            if lhs_axes[1] != k_axis
                || rhs_axes[0] != k_axis
                || out_axes.contains(&k_axis)
                || out_axes[0] == out_axes[1]
                || out_accesses.iter().any(|a| tiled_axes(a) != out_axes)
            {
                return input_err_noloc!(LowerMksErr::UnsupportedStructure {
                    detail: "contraction operands must be laid out as [M, K] x [K, N] -> [M, N]",
                });
            }
            let acc_tile_ty = TileType::get(ctx, vec![lhs_shape[0], rhs_shape[1]], acc_dtype);

            // Initialize accumulator before the stream loop.
            let zero = TileZeroOp::new(ctx, acc_tile_ty);
            zero.get_operation().insert_at_back(tbody, ctx);
            let acc_init = zero.get_result_res(ctx);

            // Stream loop `mkt.for`.
            let stream_tile = match schedule.placement(plan.axis) {
                Some(AxisPlacement::Stream { tile, .. }) => tile,
                _ => return input_err_noloc!(LowerMksErr::MalformedKernel),
            };
            let stream_bound = dim_to_bound(&axis_dims[plan.axis.index()], stream_tile);
            let for_op = ForOp::new(ctx, stream_bound, vec![acc_init])?;
            for_op.get_operation().insert_at_back(tbody, ctx);

            let fb = for_op.get_body_block(ctx);
            let step_coord = for_op.step_coord(ctx);
            let acc_iter = fb.deref(ctx).get_argument(1);

            let mut loop_coords = axis_coords.clone();
            loop_coords.insert(plan.axis, step_coord);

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

            // Load demanded stream inputs via `mkt.load_tile`.
            let mut loop_tiles: HashMap<Value, Value> = HashMap::new();
            for &in_idx in &pass.demanded_inputs {
                let (coords, offset, tile_shape) =
                    build_tile_offset(&in_accesses[in_idx], &schedule, &loop_coords)?;
                let tile_ty = TileType::get(ctx, tile_shape, in_dtypes[in_idx]);
                let gbuf_arg = task_arg(ctx, in_gbufs[in_idx]);
                let ld = LoadTileOp::new(ctx, gbuf_arg, coords, offset, OobFill::Zero, tile_ty)?;
                ld.get_operation().insert_at_back(fb, ctx);
                loop_tiles.insert(k_body_args[in_idx], ld.get_result_tile(ctx));
            }

            // Lower ops inside the stream pass.
            let mut acc_next = acc_iter;
            for &op in pass_ops {
                if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
                    let l_tile = loop_tiles[&c.get_operand_lhs(ctx)];
                    let r_tile = loop_tiles[&c.get_operand_rhs(ctx)];
                    let mma = MmaOp::new(ctx, l_tile, r_tile, acc_next)?;
                    mma.get_operation().insert_at_back(fb, ctx);
                    acc_next = mma.get_result_res(ctx);
                } else {
                    lower_flat_tile_op(ctx, fb, op, &mut loop_tiles)?;
                }
            }

            YieldOp::new(ctx, vec![acc_next])
                .get_operation()
                .insert_at_back(fb, ctx);

            let acc_final = for_op.get_operation().deref(ctx).get_result(0);
            field_to_tile.insert(c_res, acc_final);

            // Lower epilogue ops after `mkt.for`.
            for &op in epilogue_ops {
                lower_flat_tile_op(ctx, tbody, op, &mut field_to_tile)?;
            }
        }
        PhaseBody::Flat(ops) => {
            // Standalone non-stream kernel (e.g. elementwise with `stream = []`).
            for i in 0..num_inputs {
                let (coords, offset, tile_shape) =
                    build_tile_offset(&in_accesses[i], &schedule, &axis_coords)?;
                let tile_ty = TileType::get(ctx, tile_shape, in_dtypes[i]);
                let gbuf_arg = task_arg(ctx, in_gbufs[i]);
                let ld = LoadTileOp::new(ctx, gbuf_arg, coords, offset, OobFill::Zero, tile_ty)?;
                ld.get_operation().insert_at_back(tbody, ctx);
                field_to_tile.insert(k_body_args[i], ld.get_result_tile(ctx));
            }
            for &op in ops {
                lower_flat_tile_op(ctx, tbody, op, &mut field_to_tile)?;
            }
        }
    }

    // Store yielded outputs and signal outgoing Events.
    let yield_op = kernel
        .yield_op(ctx)
        .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?;
    let yielded_vals: Vec<Value> = {
        let op_ref = yield_op.get_operation().deref(ctx);
        (0..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    };
    for (out_idx, &y_field) in yielded_vals.iter().enumerate() {
        let tile = field_to_tile[&y_field];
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

// =======================================================================
// Helpers
// =======================================================================

fn lower_flat_tile_op(
    ctx: &mut Context,
    block: Ptr<pliron::basic_block::BasicBlock>,
    op: Ptr<Operation>,
    val_map: &mut HashMap<Value, Value>,
) -> Result<()> {
    if let Some(cast) = Operation::get_op::<CastOp>(op, ctx) {
        let src = val_map[&cast.get_operand_input(ctx)];
        let res_field = cast.get_result_res(ctx);
        let dst_dtype = FieldType::of_value(ctx, res_field)?.dtype();
        let tc = TileCastOp::new(ctx, src, dst_dtype)?;
        tc.get_operation().insert_at_back(block, ctx);
        val_map.insert(res_field, tc.get_result_res(ctx));
        return Ok(());
    }
    if let Some(relu) = Operation::get_op::<ReluOp>(op, ctx) {
        let src = val_map[&relu.get_operand_input(ctx)];
        let res_field = relu.get_result_res(ctx);
        let tr = TileReluOp::new(ctx, src)?;
        tr.get_operation().insert_at_back(block, ctx);
        val_map.insert(res_field, tr.get_result_res(ctx));
        return Ok(());
    }
    let op_name = Operation::get_opid(op, ctx).to_string();
    input_err_noloc!(LowerMksErr::UnsupportedOp { op_name })
}

fn tensor_val_to_typed_gbuf(
    ctx: &Context,
    val: Value,
) -> Result<pliron::r#type::TypedHandle<GBufferType>> {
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

/// The axes a buffer is tiled by, in dimension order.
fn tiled_axes(map: &AccessMap) -> Vec<AxisId> {
    map.entries()
        .iter()
        .filter_map(|e| match e {
            AccessEntry::Axis(ax) => Some(*ax),
            AccessEntry::PinnedZero => None,
        })
        .collect()
}

fn access_tile_shape(map: &AccessMap, schedule: &dialect_mks::ScheduleAttr) -> Result<Vec<i64>> {
    let mut shape = Vec::new();
    for &entry in map.entries() {
        if let AccessEntry::Axis(ax) = entry {
            let tile = schedule
                .placement(ax)
                .ok_or_else(|| pliron::input_error_noloc!(LowerMksErr::MalformedKernel))?
                .tile();
            shape.push(tile);
        }
    }
    Ok(shape)
}

fn build_tile_offset(
    map: &AccessMap,
    schedule: &dialect_mks::ScheduleAttr,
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
    schedule: &dialect_mks::ScheduleAttr,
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
    use dialect_mkg::ops::{GraphOp, MatmulOp};
    use dialect_mks::{ScheduleConfig, passes::schedule_graph};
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
    #[case::stream_step(true, vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)], BoundExpr::Static(32))]
    #[case::task_wait(false, vec![DimTrigger::Uniform(1), DimTrigger::Uniform(32)], BoundExpr::Static(1))]
    fn lower_mks_to_mkt_emits_and_roundtrips_stage_a(
        #[case] enable_stream_step_wait: bool,
        #[case] expected_triggers: Vec<DimTrigger>,
        #[case] expected_ev_dim1: BoundExpr,
    ) {
        let ctx = &mut Context::new();
        let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
        let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
        let g = GraphOp::new(ctx, ident!("two_mm"), vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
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
        let parsed = Operation::get_op::<MktGraphOp>(parsed_op, ctx).expect("mkt.graph");
        verify_mkt_graph(ctx, parsed).expect_ok(ctx);

        let entry_a = parsed.get_entry_block(ctx);
        let allocs: Vec<AllocaOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<AllocaOp>(op, ctx))
            .collect();
        let events: Vec<EventFamilyOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<EventFamilyOp>(op, ctx))
            .collect();
        let tasks: Vec<TaskFamilyOp> = entry_a
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<TaskFamilyOp>(op, ctx))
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
        let ev_ty = EventType::of_value(ctx, events[0].get_result_event(ctx)).unwrap();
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
        let g = GraphOp::new(ctx, ident!("clustered"), vec![x_ty, w_ty]).expect_ok(ctx);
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
        let g = GraphOp::new(ctx, ident!("aliased"), vec![x_ty, w_ty]).expect_ok(ctx);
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
