//! Reads a verified Stage-B (warp-specialized) [`MktGraphOp`] into a target-neutral
//! [`MegakernelPlan`].
//!
//! Targets emit each role from a template, so the plan must say everything the IR
//! says. Whatever the template cannot express is refused here: skipping an op would
//! emit a kernel that differs from the one that was verified.

use std::collections::{BTreeSet, HashMap};

use common::{DType, Dim, TypeExt};
use dialect_mkt::{
    AllocaOp, BoundExpr, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp,
    ChannelTxType, EventCoordAttr, EventCoordEntry, EventFamilyOp, EventSignalOp, EventType,
    EventWaitOp, ForOp, GBufferType, LoadAsyncOp, MktGraphOp, MmaAsyncOp, OobFill, RoleEndOp,
    RoleKind, RoleOp, StoreAsyncOp, TaskFamilyOp, TileCastOp, TileOffsetAttr, TileOffsetEntry,
    TileReluOp, TileType, TileZeroOp, WaitOp, WritePageOp, YieldOp, is_task_warp_specialized,
    verify_mkt_graph,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface, context::Context, op::Op, operation::Operation,
    printable::Printable, value::Value,
};

use crate::{
    MkgenError,
    plan::{
        BufRef, BufSpec, ChannelSpec, CoordSource, EventSpec, EventSyncSpec, MegakernelPlan,
        TaskSpec, TransferSpec,
    },
};

// =======================================================================
// Extraction Entry Point
// =======================================================================

pub fn extract_plan(ctx: &Context, graph: MktGraphOp) -> Result<MegakernelPlan, MkgenError> {
    // Always verify before codegen (Criterion 5).
    verify_mkt_graph(ctx, graph).map_err(|e| MkgenError::VerifyFailed {
        message: e.disp(ctx).to_string(),
    })?;

    let graph_name = graph.get_symbol_name(ctx).to_string();
    let entry = graph.get_entry_block(ctx);

    let mut sym_set: BTreeSet<String> = BTreeSet::new();
    let mut external_bufs = Vec::new();
    let mut alloc_bufs = Vec::new();
    let mut events = Vec::new();
    let mut buf_map: HashMap<Value, BufRef> = HashMap::new();
    let mut event_map: HashMap<Value, usize> = HashMap::new();

    // 1. External mkt.gbuffer arguments.
    let num_ext = entry.deref(ctx).get_num_arguments();
    for i in 0..num_ext {
        let val = entry.deref(ctx).get_argument(i);
        let gbuf = GBufferType::of_value(ctx, val).map_err(|_| MkgenError::Unsupported {
            detail: format!("graph arg {i} is not mkt.gbuffer"),
        })?;
        let shape = gbuf.shape().to_vec();
        let (dtype, device) = (gbuf.dtype(), gbuf.device());
        drop(gbuf);
        if shape.len() != 2 {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "only 2D mkt.gbuffer supported in Hero 1, got rank {}",
                    shape.len()
                ),
            });
        }
        collect_dim_syms(&shape, &mut sym_set);
        let name = format!("buf_{i}");
        buf_map.insert(val, BufRef::External(i));
        external_bufs.push(BufSpec {
            id: i,
            name,
            is_external: true,
            shape,
            dtype,
            device,
        });
    }

    // 2. Walk graph body ops: alloca, event_family, task_family.
    let mut task_ops: Vec<TaskFamilyOp> = Vec::new();
    for op in entry.iter(ctx) {
        if let Some(alloc) = Operation::get_op::<AllocaOp>(op, ctx) {
            let val = alloc.get_result_buf(ctx);
            let gbuf = GBufferType::of_value(ctx, val).map_err(|_| MkgenError::Unsupported {
                detail: "alloca result is not mkt.gbuffer".to_string(),
            })?;
            let shape = gbuf.shape().to_vec();
            let (dtype, device) = (gbuf.dtype(), gbuf.device());
            drop(gbuf);
            if shape.len() != 2 {
                return Err(MkgenError::Unsupported {
                    detail: format!(
                        "only 2D alloca supported in Hero 1, got rank {}",
                        shape.len()
                    ),
                });
            }
            collect_dim_syms(&shape, &mut sym_set);
            let id = alloc_bufs.len();
            buf_map.insert(val, BufRef::Alloc(id));
            alloc_bufs.push(BufSpec {
                id,
                name: format!("alloc_{id}"),
                is_external: false,
                shape,
                dtype,
                device,
            });
        } else if let Some(ev) = Operation::get_op::<EventFamilyOp>(op, ctx) {
            let val = ev.get_result_event(ctx);
            let ev_ty = EventType::of_value(ctx, val).map_err(|_| MkgenError::Unsupported {
                detail: "event_family result is not mkt.event".to_string(),
            })?;
            let bounds = ev_ty.bounds().to_vec();
            drop(ev_ty);
            for b in &bounds {
                collect_bound_sym(b, &mut sym_set);
            }
            let triggers = ev
                .get_attr_triggers(ctx)
                .ok_or_else(|| MkgenError::Unsupported {
                    detail: "event_family missing triggers attribute".to_string(),
                })?
                .triggers()
                .to_vec();
            let id = events.len();
            event_map.insert(val, id);
            events.push(EventSpec {
                id,
                name: format!("ev_{id}"),
                bounds,
                triggers,
            });
        } else if let Some(task) = Operation::get_op::<TaskFamilyOp>(op, ctx) {
            task_ops.push(task);
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "unexpected op `{}` in mkt.graph",
                    Operation::get_opid(op, ctx)
                ),
            });
        }
    }

    if task_ops.is_empty() {
        return Err(MkgenError::Unsupported {
            detail: "mkt.graph contains no mkt.task_family ops".to_string(),
        });
    }

    // 3. Extract each Stage-B TaskFamilyOp.
    let mut tasks = Vec::with_capacity(task_ops.len());
    for (index, task) in task_ops.into_iter().enumerate() {
        let spec = extract_task(ctx, index, task, &buf_map, &event_map, &mut sym_set)?;
        tasks.push(spec);
    }

    Ok(MegakernelPlan {
        graph_name,
        sym_dims: sym_set.into_iter().collect(),
        external_bufs,
        alloc_bufs,
        events,
        tasks,
    })
}

fn collect_dim_syms(dims: &[Dim], syms: &mut BTreeSet<String>) {
    for d in dims {
        if let Dim::Symbolic(id) = d {
            syms.insert(id.to_string());
        }
    }
}

fn collect_bound_sym(bound: &BoundExpr, syms: &mut BTreeSet<String>) {
    if let BoundExpr::CdivSym { sym, .. } = bound {
        syms.insert(sym.to_string());
    }
}

// =======================================================================
// Per-Task Extraction
// =======================================================================

#[derive(Debug, Clone, Copy)]
enum TaskValueKind {
    GridCoord(usize),
    Buf(BufRef),
    Event(usize),
    ChannelTx(usize),
    ChannelRx(usize),
}

fn extract_task(
    ctx: &Context,
    index: usize,
    task: TaskFamilyOp,
    buf_map: &HashMap<Value, BufRef>,
    event_map: &HashMap<Value, usize>,
    sym_set: &mut BTreeSet<String>,
) -> Result<TaskSpec, MkgenError> {
    let task_name = task.get_symbol_name(ctx).to_string();
    if !is_task_warp_specialized(ctx, task) {
        return Err(MkgenError::NotWarpSpecialized { task: task_name });
    }

    let grid_bounds = task
        .get_attr_grid(ctx)
        .ok_or_else(|| MkgenError::Unsupported {
            detail: format!("task `@{task_name}` missing grid attribute"),
        })?
        .bounds()
        .to_vec();
    if grid_bounds.len() != 2 {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` must have a 2D grid, got {}D",
                grid_bounds.len()
            ),
        });
    }
    for b in &grid_bounds {
        collect_bound_sym(b, sym_set);
    }
    let grid = [grid_bounds[0].clone(), grid_bounds[1].clone()];

    // Map task body block args to their outer meanings.
    let body = task.get_body_block(ctx);
    let mut task_vals: HashMap<Value, TaskValueKind> = HashMap::new();
    for g in 0..2 {
        let arg = body.deref(ctx).get_argument(g);
        task_vals.insert(arg, TaskValueKind::GridCoord(g));
    }
    let num_opds = task.get_operation().deref(ctx).get_num_operands();
    for i in 0..num_opds {
        let outer_val = task.get_operation().deref(ctx).get_operand(i);
        let body_arg = body.deref(ctx).get_argument(2 + i);
        if let Some(&bref) = buf_map.get(&outer_val) {
            task_vals.insert(body_arg, TaskValueKind::Buf(bref));
        } else if let Some(&eid) = event_map.get(&outer_val) {
            task_vals.insert(body_arg, TaskValueKind::Event(eid));
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!("task `@{task_name}` captures unknown operand {i}"),
            });
        }
    }

    // Collect channels and roles inside task body.
    let mut channels: Vec<ChannelSpec> = Vec::new();
    let mut loader_role: Option<RoleOp> = None;
    let mut consumer_role: Option<RoleOp> = None;
    let mut storer_role: Option<RoleOp> = None;

    for op in body.iter(ctx) {
        if let Some(ch) = Operation::get_op::<ChannelOp>(op, ctx) {
            let tx = ch.get_result_tx(ctx);
            let rx = ch.get_result_rx(ctx);
            let tx_ty = ChannelTxType::of_value(ctx, tx).map_err(|_| MkgenError::Unsupported {
                detail: "invalid channel tx type".to_string(),
            })?;
            let shape = tx_ty.shape();
            if shape.len() != 2 {
                return Err(MkgenError::Unsupported {
                    detail: format!(
                        "task `@{task_name}` channel must be 2D, got rank {}",
                        shape.len()
                    ),
                });
            }
            let spec = ChannelSpec {
                depth: tx_ty.depth(),
                shape: [shape[0], shape[1]],
                dtype: tx_ty.dtype(),
            };
            drop(tx_ty);
            let ch_id = channels.len();
            channels.push(spec);
            task_vals.insert(tx, TaskValueKind::ChannelTx(ch_id));
            task_vals.insert(rx, TaskValueKind::ChannelRx(ch_id));
        } else if let Some(role) = Operation::get_op::<RoleOp>(op, ctx) {
            let cfg = role
                .get_attr_cfg(ctx)
                .ok_or_else(|| MkgenError::Unsupported {
                    detail: "role missing cfg".to_string(),
                })?;
            let slot = match cfg.kind() {
                RoleKind::Loader => &mut loader_role,
                RoleKind::Consumer => &mut consumer_role,
                RoleKind::Storer => &mut storer_role,
            };
            set_once(slot, role, "role of each kind", &task_name)?;
        } else if Operation::is_op::<YieldOp>(op, ctx) {
            // Expected unit yield terminator.
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "unexpected op `{}` in warp-specialized task `@{task_name}`",
                    Operation::get_opid(op, ctx)
                ),
            });
        }
    }

    let loader = loader_role.ok_or_else(|| MkgenError::Unsupported {
        detail: format!("task `@{task_name}` missing @loader role"),
    })?;
    let consumer = consumer_role.ok_or_else(|| MkgenError::Unsupported {
        detail: format!("task `@{task_name}` missing @consumer role"),
    })?;
    let storer = storer_role.ok_or_else(|| MkgenError::Unsupported {
        detail: format!("task `@{task_name}` missing @storer role"),
    })?;

    // Extract role configs.
    let loader_cfg = loader.get_attr_cfg(ctx).unwrap();
    let consumer_cfg = consumer.get_attr_cfg(ctx).unwrap();
    let storer_cfg = storer.get_attr_cfg(ctx).unwrap();

    // Parse @consumer first so we know which channel is A (lhs), B (rhs), and Out.
    if channels.len() != 3 {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` must have 3 channels (A, B, out), got {}",
                channels.len()
            ),
        });
    }
    let cons_info = extract_consumer(ctx, &task_name, consumer, &task_vals)?;
    collect_bound_sym(&cons_info.k_bound, sym_set);

    // Parse @loader using the A/B channel ids discovered from @consumer.
    let load_info = extract_loader(
        ctx,
        &task_name,
        loader,
        &task_vals,
        cons_info.ch_a_id,
        cons_info.ch_b_id,
    )?;

    // Parse @storer using the Out channel id discovered from @consumer.
    let store_info = extract_storer(ctx, &task_name, storer, &task_vals, cons_info.ch_out_id)?;

    let ch_a = channels[cons_info.ch_a_id].clone();
    let ch_b = channels[cons_info.ch_b_id].clone();
    let ch_out = channels[cons_info.ch_out_id].clone();

    let bm = ch_a.shape[0];
    let bk = ch_a.shape[1];
    let bn = ch_b.shape[1];
    let in_dtype = ch_a.dtype;
    let out_dtype = ch_out.dtype;
    let accum_dtype = cons_info.accum_dtype;

    let smem_bytes = ch_a.total_bytes() + ch_b.total_bytes() + ch_out.total_bytes();

    Ok(TaskSpec {
        index,
        name: task_name,
        grid,
        k_bound: cons_info.k_bound,
        bm,
        bn,
        bk,
        in_dtype,
        accum_dtype,
        out_dtype,
        ch_a,
        ch_b,
        ch_out,
        task_waits: load_info.task_waits,
        step_waits: load_info.step_waits,
        load_a: load_info.load_a,
        load_b: load_info.load_b,
        apply_relu: cons_info.apply_relu,
        store_out: store_info.store_out,
        signals: store_info.signals,
        loader_warps: loader_cfg.warps(),
        loader_regs: loader_cfg.regs(),
        consumer_warps: consumer_cfg.warps(),
        consumer_regs: consumer_cfg.regs(),
        storer_warps: storer_cfg.warps(),
        storer_regs: storer_cfg.regs(),
        smem_bytes,
    })
}

fn map_role_args(
    ctx: &Context,
    role: RoleOp,
    task_vals: &HashMap<Value, TaskValueKind>,
) -> HashMap<Value, TaskValueKind> {
    let entry = role.get_entry_block(ctx);
    let num_opds = role.get_operation().deref(ctx).get_num_operands();
    let mut map = HashMap::with_capacity(num_opds);
    for i in 0..num_opds {
        let outer = role.get_operation().deref(ctx).get_operand(i);
        let inner = entry.deref(ctx).get_argument(i);
        if let Some(&kind) = task_vals.get(&outer) {
            map.insert(inner, kind);
        }
    }
    map
}

/// Fills `slot`, refusing a second value: the templates have room for one.
fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    what: &str,
    task_name: &str,
) -> Result<(), MkgenError> {
    if slot.replace(value).is_some() {
        return Err(MkgenError::Unsupported {
            detail: format!("`@{task_name}` has more than one {what}"),
        });
    }
    Ok(())
}

struct ConsumerInfo {
    k_bound: BoundExpr,
    ch_a_id: usize,
    ch_b_id: usize,
    ch_out_id: usize,
    accum_dtype: DType,
    apply_relu: bool,
}

/// Reads `@consumer`, which must compute exactly
/// `out = epilogue(sum over k of pop(A) @ pop(B))`, starting from zero.
fn extract_consumer(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_vals: &HashMap<Value, TaskValueKind>,
) -> Result<ConsumerInfo, MkgenError> {
    let role_vals = map_role_args(ctx, role, task_vals);
    let unsupported = |detail: &str| MkgenError::Unsupported {
        detail: format!("@consumer of `@{task_name}`: {detail}"),
    };

    let mut zero: Option<Value> = None;
    let mut mma_loop: Option<MmaLoop> = None;
    // The tile the epilogue has produced so far; every op must continue this chain.
    let mut current: Option<Value> = None;
    let mut casts = 0;
    let mut apply_relu = false;
    let mut written = false;
    let mut ch_out_id: Option<usize> = None;

    for op in role.get_entry_block(ctx).iter(ctx) {
        if let Some(z) = Operation::get_op::<TileZeroOp>(op, ctx) {
            set_once(&mut zero, z.get_result_res(ctx), "mkt.tile_zero", task_name)?;
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            let info = extract_mma_loop(ctx, task_name, for_op, &role_vals)?;
            if Some(info.init) != zero {
                return Err(unsupported("the accumulator must start from mkt.tile_zero"));
            }
            current = Some(info.result);
            set_once(&mut mma_loop, info, "mkt.for", task_name)?;
        } else if let Some(cast) = Operation::get_op::<TileCastOp>(op, ctx) {
            if Some(cast.get_operand_input(ctx)) != current || written {
                return Err(unsupported("mkt.tile_cast is not part of the output chain"));
            }
            casts += 1;
            current = Some(cast.get_result_res(ctx));
        } else if let Some(relu) = Operation::get_op::<TileReluOp>(op, ctx) {
            if Some(relu.get_operand_input(ctx)) != current || written {
                return Err(unsupported("mkt.tile_relu is not part of the output chain"));
            }
            apply_relu = true;
            current = Some(relu.get_result_res(ctx));
        } else if let Some(write) = Operation::get_op::<WritePageOp>(op, ctx) {
            if Some(write.get_operand_tile(ctx)) != current || written {
                return Err(unsupported(
                    "mkt.write_page must store the final tile, once",
                ));
            }
            written = true;
        } else if let Some(push) = Operation::get_op::<ChPushOp>(op, ctx) {
            if let Some(&TaskValueKind::ChannelTx(cid)) = role_vals.get(&push.get_operand_tx(ctx)) {
                set_once(&mut ch_out_id, cid, "output mkt.ch_push", task_name)?;
            }
        } else if !(Operation::is_op::<ChAcquireOp>(op, ctx)
            || Operation::is_op::<RoleEndOp>(op, ctx))
        {
            return Err(unsupported(&format!(
                "unsupported op `{}`",
                Operation::get_opid(op, ctx)
            )));
        }
    }
    // The template converts once. A second cast would round twice.
    if casts > 1 {
        return Err(unsupported("more than one mkt.tile_cast"));
    }

    let mma = mma_loop.ok_or_else(|| unsupported("missing mkt.for"))?;
    Ok(ConsumerInfo {
        k_bound: mma.bound,
        ch_a_id: mma.ch_a_id,
        ch_b_id: mma.ch_b_id,
        ch_out_id: ch_out_id.ok_or_else(|| unsupported("missing output mkt.ch_push"))?,
        accum_dtype: mma.accum_dtype,
        apply_relu,
    })
}

/// The consumer's stream loop: `acc += pop(A) @ pop(B)`.
struct MmaLoop {
    bound: BoundExpr,
    init: Value,
    result: Value,
    ch_a_id: usize,
    ch_b_id: usize,
    accum_dtype: DType,
}

fn extract_mma_loop(
    ctx: &Context,
    task_name: &str,
    for_op: ForOp,
    role_vals: &HashMap<Value, TaskValueKind>,
) -> Result<MmaLoop, MkgenError> {
    let unsupported = |detail: &str| MkgenError::Unsupported {
        detail: format!("@consumer loop of `@{task_name}`: {detail}"),
    };
    let body = for_op.get_body_block(ctx);
    if for_op.get_operation().deref(ctx).get_num_operands() != 1 {
        return Err(unsupported("must carry exactly the accumulator tile"));
    }

    let mut page_to_ch: HashMap<Value, usize> = HashMap::new();
    let mut mma: Option<MmaAsyncOp> = None;
    // The accumulator once the MMA has finished.
    let mut summed: Option<Value> = None;
    let mut yielded: Option<Value> = None;
    for op in body.iter(ctx) {
        if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx) {
            if let Some(&TaskValueKind::ChannelRx(cid)) = role_vals.get(&pop.get_operand_rx(ctx)) {
                page_to_ch.insert(pop.get_result_page(ctx), cid);
            }
        } else if let Some(m) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
            set_once(&mut mma, m, "mkt.mma_async", task_name)?;
        } else if Operation::is_op::<WaitOp>(op, ctx) {
            let acc = mma.map(|m| m.get_result_out_accum(ctx));
            let op_ref = op.deref(ctx);
            for i in 0..op_ref.get_num_results() {
                if Some(op_ref.get_operand(1 + i)) == acc {
                    summed = Some(op_ref.get_result(i));
                }
            }
        } else if Operation::is_op::<YieldOp>(op, ctx) {
            yielded = Some(op.deref(ctx).get_operand(0));
        } else if !Operation::is_op::<ChReleaseOp>(op, ctx) {
            return Err(unsupported(&format!(
                "unsupported op `{}`",
                Operation::get_opid(op, ctx)
            )));
        }
    }

    let mma = mma.ok_or_else(|| unsupported("missing mkt.mma_async"))?;
    let accum = body.deref(ctx).get_argument(1);
    if mma.get_operand_accum(ctx) != accum || summed.is_none() || yielded != summed {
        return Err(unsupported(
            "must add each product to the carried accumulator",
        ));
    }
    let channel = |page: Value| {
        page_to_ch
            .get(&page)
            .copied()
            .ok_or_else(|| unsupported("MMA operands must be popped in the same iteration"))
    };
    let for_ref = for_op.get_operation().deref(ctx);
    Ok(MmaLoop {
        bound: for_op
            .get_attr_bound(ctx)
            .ok_or_else(|| unsupported("missing bound"))?
            .bound()
            .clone(),
        init: for_ref.get_operand(0),
        result: for_ref.get_result(0),
        ch_a_id: channel(mma.get_operand_lhs(ctx))?,
        ch_b_id: channel(mma.get_operand_rhs(ctx))?,
        accum_dtype: TileType::of_value(ctx, accum)
            .map_err(|_| unsupported("accumulator is not mkt.tile"))?
            .dtype(),
    })
}

struct LoaderInfo {
    task_waits: Vec<EventSyncSpec>,
    step_waits: Vec<EventSyncSpec>,
    load_a: TransferSpec,
    load_b: TransferSpec,
}

fn extract_loader(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_vals: &HashMap<Value, TaskValueKind>,
    ch_a_id: usize,
    ch_b_id: usize,
) -> Result<LoaderInfo, MkgenError> {
    let role_vals = map_role_args(ctx, role, task_vals);
    let entry = role.get_entry_block(ctx);

    let mut task_waits = Vec::new();
    let mut step_waits = Vec::new();
    let mut load_a: Option<TransferSpec> = None;
    let mut load_b: Option<TransferSpec> = None;

    for op in entry.iter(ctx) {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            task_waits.push(extract_event_sync(
                ctx,
                wait.event(ctx),
                &wait.coord_operands(ctx),
                wait.get_attr_coord(ctx),
                &role_vals,
                None,
            )?);
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            if load_a.is_some() || load_b.is_some() {
                return Err(MkgenError::Unsupported {
                    detail: format!("@loader of `@{task_name}` has more than one mkt.for"),
                });
            }
            let step_val = for_op.step_coord(ctx);
            let mut page_to_ch: HashMap<Value, usize> = HashMap::new();
            let loop_blk = for_op.get_body_block(ctx);
            for lop in loop_blk.iter(ctx) {
                if let Some(wait) = Operation::get_op::<EventWaitOp>(lop, ctx) {
                    step_waits.push(extract_event_sync(
                        ctx,
                        wait.event(ctx),
                        &wait.coord_operands(ctx),
                        wait.get_attr_coord(ctx),
                        &role_vals,
                        Some(step_val),
                    )?);
                } else if let Some(acq) = Operation::get_op::<ChAcquireOp>(lop, ctx) {
                    let tx = acq.get_operand_tx(ctx);
                    if let Some(&TaskValueKind::ChannelTx(cid)) = role_vals.get(&tx) {
                        page_to_ch.insert(acq.get_result_page(ctx), cid);
                    }
                } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(lop, ctx) {
                    let in_page = load.page(ctx);
                    let cid = *page_to_ch
                        .get(&in_page)
                        .ok_or_else(|| MkgenError::Unsupported {
                            detail: format!("load_async in `@{task_name}` uses unknown page"),
                        })?;
                    // The TMA descriptor hard-wires a zero fill.
                    if load.get_attr_oob(ctx).map(|a| a.fill()) != Some(OobFill::Zero) {
                        return Err(MkgenError::Unsupported {
                            detail: format!("load_async in `@{task_name}` must fill with zero"),
                        });
                    }
                    let spec = extract_transfer(
                        ctx,
                        load.gbuf(ctx),
                        load.page(ctx),
                        &load.coord_operands(ctx),
                        load.get_attr_offset(ctx),
                        &role_vals,
                        Some(step_val),
                    )?;
                    let slot = if cid == ch_a_id {
                        &mut load_a
                    } else if cid == ch_b_id {
                        &mut load_b
                    } else {
                        return Err(MkgenError::Unsupported {
                            detail: format!("@loader of `@{task_name}` fills an unused channel"),
                        });
                    };
                    set_once(slot, spec, "load_async per channel", task_name)?;
                } else if Operation::is_op::<ChPushAsyncOp>(lop, ctx)
                    || Operation::is_op::<YieldOp>(lop, ctx)
                {
                    // Expected push/yield.
                } else {
                    return Err(MkgenError::Unsupported {
                        detail: format!(
                            "unsupported op `{}` in @loader loop of `@{task_name}`",
                            Operation::get_opid(lop, ctx)
                        ),
                    });
                }
            }
        } else if Operation::is_op::<RoleEndOp>(op, ctx) {
            // Terminator.
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "unsupported op `{}` in @loader of `@{task_name}`",
                    Operation::get_opid(op, ctx)
                ),
            });
        }
    }

    Ok(LoaderInfo {
        task_waits,
        step_waits,
        load_a: load_a.ok_or_else(|| MkgenError::Unsupported {
            detail: format!("@loader of `@{task_name}` missing load_async for channel A"),
        })?,
        load_b: load_b.ok_or_else(|| MkgenError::Unsupported {
            detail: format!("@loader of `@{task_name}` missing load_async for channel B"),
        })?,
    })
}

struct StorerInfo {
    store_out: TransferSpec,
    signals: Vec<EventSyncSpec>,
}

fn extract_storer(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_vals: &HashMap<Value, TaskValueKind>,
    ch_out_id: usize,
) -> Result<StorerInfo, MkgenError> {
    let role_vals = map_role_args(ctx, role, task_vals);
    let entry = role.get_entry_block(ctx);

    let mut store_out: Option<TransferSpec> = None;
    let mut signals = Vec::new();

    for op in entry.iter(ctx) {
        if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx) {
            let rx = pop.get_operand_rx(ctx);
            if let Some(&TaskValueKind::ChannelRx(cid)) = role_vals.get(&rx)
                && cid != ch_out_id
            {
                return Err(MkgenError::Unsupported {
                    detail: format!("@storer of `@{task_name}` pops unexpected channel"),
                });
            }
        } else if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
            let spec = extract_transfer(
                ctx,
                store.gbuf(ctx),
                store.page(ctx),
                &store.coord_operands(ctx),
                store.get_attr_offset(ctx),
                &role_vals,
                None,
            )?;
            set_once(&mut store_out, spec, "store_async", task_name)?;
        } else if let Some(sig) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(extract_event_sync(
                ctx,
                sig.event(ctx),
                &sig.coord_operands(ctx),
                sig.get_attr_coord(ctx),
                &role_vals,
                None,
            )?);
        } else if Operation::is_op::<WaitOp>(op, ctx)
            || Operation::is_op::<ChReleaseOp>(op, ctx)
            || Operation::is_op::<RoleEndOp>(op, ctx)
        {
            // Expected wait/release/end.
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "unsupported op `{}` in @storer of `@{task_name}`",
                    Operation::get_opid(op, ctx)
                ),
            });
        }
    }

    Ok(StorerInfo {
        store_out: store_out.ok_or_else(|| MkgenError::Unsupported {
            detail: format!("@storer of `@{task_name}` missing store_async"),
        })?,
        signals,
    })
}

fn resolve_coord(
    val: Value,
    role_vals: &HashMap<Value, TaskValueKind>,
    step_val: Option<Value>,
) -> Result<CoordSource, MkgenError> {
    if step_val == Some(val) {
        return Ok(CoordSource::StreamStep);
    }
    match role_vals.get(&val) {
        Some(&TaskValueKind::GridCoord(idx)) => Ok(CoordSource::Grid(idx)),
        _ => Err(MkgenError::Unsupported {
            detail: "coordinate operand is neither a grid coord nor loop step".to_string(),
        }),
    }
}

fn extract_event_sync(
    _ctx: &Context,
    event_val: Value,
    coord_opds: &[Value],
    coord_attr: Option<EventCoordAttr>,
    role_vals: &HashMap<Value, TaskValueKind>,
    step_val: Option<Value>,
) -> Result<EventSyncSpec, MkgenError> {
    let Some(&TaskValueKind::Event(event_id)) = role_vals.get(&event_val) else {
        return Err(MkgenError::Unsupported {
            detail: "event_wait/signal references unknown event".to_string(),
        });
    };
    let attr = coord_attr.ok_or_else(|| MkgenError::Unsupported {
        detail: "event_wait/signal missing coord attribute".to_string(),
    })?;
    let mut coord_map = Vec::with_capacity(attr.entries().len());
    for &entry in attr.entries() {
        match entry {
            EventCoordEntry::Div { arg_idx, divisor } => {
                let src = resolve_coord(coord_opds[arg_idx], role_vals, step_val)?;
                coord_map.push(Some((src, divisor)));
            }
            EventCoordEntry::Zero => coord_map.push(None),
        }
    }
    Ok(EventSyncSpec {
        event_id,
        coord_map,
    })
}

fn extract_transfer(
    ctx: &Context,
    gbuf_val: Value,
    page_val: Value,
    coord_opds: &[Value],
    offset_attr: Option<TileOffsetAttr>,
    role_vals: &HashMap<Value, TaskValueKind>,
    step_val: Option<Value>,
) -> Result<TransferSpec, MkgenError> {
    let Some(&TaskValueKind::Buf(buf)) = role_vals.get(&gbuf_val) else {
        return Err(MkgenError::Unsupported {
            detail: "transfer references unknown gbuf".to_string(),
        });
    };
    let page_ty =
        dialect_mkt::PageType::of_value(ctx, page_val).map_err(|_| MkgenError::Unsupported {
            detail: "transfer operand is not mkt.page".to_string(),
        })?;
    let pshape = page_ty.shape();
    if pshape.len() != 2 {
        return Err(MkgenError::Unsupported {
            detail: format!("only 2D pages supported, got rank {}", pshape.len()),
        });
    }
    let shape = [pshape[0], pshape[1]];
    let dtype = page_ty.dtype();
    drop(page_ty);

    let attr = offset_attr.ok_or_else(|| MkgenError::Unsupported {
        detail: "transfer missing offset attribute".to_string(),
    })?;
    if attr.entries().len() != 2 {
        return Err(MkgenError::Unsupported {
            detail: "only 2D tile offsets supported in Hero 1".to_string(),
        });
    }
    let mut offsets = [None, None];
    for (dim, &entry) in attr.entries().iter().enumerate() {
        if let TileOffsetEntry::Scaled { arg_idx, stride } = entry {
            let src = resolve_coord(coord_opds[arg_idx], role_vals, step_val)?;
            offsets[dim] = Some((src, stride));
        }
    }

    Ok(TransferSpec {
        buf,
        offsets,
        shape,
        dtype,
    })
}
