//! Reads a verified Stage-B (warp-specialized) [`GraphOp`] into a target-neutral
//! [`MegakernelPlan`].
//!
//! Targets emit each role from a template, so the plan must say everything the IR
//! says. Whatever the template cannot express is refused here: skipping an op would
//! emit a kernel that differs from the one that was verified.

use std::collections::{BTreeSet, HashMap};

use common::{Combiner, DType, Dim, TypeExt};
use dialect_mkt::{
    AllocaOp, ArgmaxRowsOp, BoundExpr, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp,
    ChannelOp, ChannelTxType, DecodeAttnOp, EventCoordAttr, EventCoordEntry, EventSignalOp,
    EventWaitOp, EventsOp, EventsType, ForOp, GBufferType, GatherRowsOp, GraphOp, LoadAsyncOp,
    MmaAsyncOp, PadFill, ReadPageOp, RoleEndOp, RoleKind, RoleOp, StoreAsyncOp, TasksOp, TileAddOp,
    TileBroadcastOp, TileCastOp, TileConstOp, TileMulOp, TileOffsetAttr, TileOffsetEntry,
    TileReduceOp, TileReluOp, TileRsqrtOp, TileSiluOp, TileType, TileZeroOp, WaitOp, WritePageOp,
    YieldOp, is_task_structured, is_task_warp_specialized, is_tile_math, verify_mkt_graph,
};
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    printable::Printable,
    value::Value,
};

use crate::{
    MkgenError,
    plan::{
        ArgmaxTaskSpec, AttentionTaskSpec, BufRef, BufSpec, ChannelSpec, CoordSource, EventSpec,
        EventSyncSpec, GatherTaskSpec, GemmTaskSpec, InputSpec, MegakernelPlan, ScalarKind,
        ScalarProgram, TaskKind, TaskSpec, TransferSpec,
    },
    scalar::ScalarBuilder,
};

// =======================================================================
// Extraction Entry Point
// =======================================================================

pub fn extract_plan(ctx: &Context, graph: GraphOp) -> Result<MegakernelPlan, MkgenError> {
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
        if shape.is_empty() || shape.len() > 3 {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "only 1D-3D mkt.gbuffer is supported, got rank {}",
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

    // 2. Walk graph body ops: alloca, events, tasks.
    let mut task_ops: Vec<TasksOp> = Vec::new();
    for op in entry.iter(ctx) {
        if let Some(alloc) = Operation::get_op::<AllocaOp>(op, ctx) {
            let val = alloc.get_result_buf(ctx);
            let gbuf = GBufferType::of_value(ctx, val).map_err(|_| MkgenError::Unsupported {
                detail: "alloca result is not mkt.gbuffer".to_string(),
            })?;
            let shape = gbuf.shape().to_vec();
            let (dtype, device) = (gbuf.dtype(), gbuf.device());
            drop(gbuf);
            if shape.is_empty() || shape.len() > 3 {
                return Err(MkgenError::Unsupported {
                    detail: format!("only 1D-3D alloca is supported, got rank {}", shape.len()),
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
        } else if let Some(ev) = Operation::get_op::<EventsOp>(op, ctx) {
            let val = ev.get_result_events(ctx);
            let ev_ty = EventsType::of_value(ctx, val).map_err(|_| MkgenError::Unsupported {
                detail: "mkt.events result is not mkt.events".to_string(),
            })?;
            let bounds = ev_ty.bounds().to_vec();
            drop(ev_ty);
            for b in &bounds {
                collect_bound_sym(b, &mut sym_set);
            }
            let triggers = ev
                .get_attr_triggers(ctx)
                .ok_or_else(|| MkgenError::Unsupported {
                    detail: "mkt.events missing triggers attribute".to_string(),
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
        } else if let Some(task) = Operation::get_op::<TasksOp>(op, ctx) {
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
            detail: "mkt.graph contains no mkt.tasks ops".to_string(),
        });
    }

    // 3. Extract each Stage-B TasksOp.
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
    task: TasksOp,
    buf_map: &HashMap<Value, BufRef>,
    event_map: &HashMap<Value, usize>,
    sym_set: &mut BTreeSet<String>,
) -> Result<TaskSpec, MkgenError> {
    let task_name = task.get_symbol_name(ctx).to_string();
    if is_task_structured(ctx, task) {
        return extract_structured_task(ctx, index, task, buf_map, event_map, sym_set);
    }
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

    // The consumer says what each channel is for; the loader says what fills it.
    let cons = extract_consumer(ctx, &task_name, consumer, &task_vals)?;
    collect_bound_sym(&cons.stream.bound, sym_set);
    let mut load = extract_loader(ctx, &task_name, loader, &task_vals)?;
    let store = extract_storer(ctx, &task_name, storer, &task_vals, cons.ch_out)?;

    let mut take = |ch: usize, per_step: bool| {
        let (in_loop, load) = load
            .loads
            .remove(&ch)
            .ok_or_else(|| MkgenError::Unsupported {
                detail: format!("@loader of `@{task_name}` never fills a channel @consumer pops"),
            })?;
        if in_loop != per_step {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "`@{task_name}` loads a channel at a different rate than it pops it"
                ),
            });
        }
        Ok(InputSpec {
            channel: channels[ch].clone(),
            load,
        })
    };
    let a = take(cons.stream.ch_a, true)?;
    let b = cons
        .stream
        .ch_b
        .iter()
        .map(|&ch| take(ch, true))
        .collect::<Result<Vec<_>, _>>()?;
    let side = cons
        .ch_side
        .iter()
        .map(|&ch| take(ch, false))
        .collect::<Result<Vec<_>, _>>()?;
    if !load.loads.is_empty() {
        return Err(MkgenError::Unsupported {
            detail: format!("@loader of `@{task_name}` fills an unused channel"),
        });
    }

    let ch_out = channels[cons.ch_out].clone();
    let [bm, bk] = a.channel.shape;
    let bn = b[0].channel.shape[1];
    let in_dtype = a.channel.dtype;
    if b.iter()
        .any(|b| b.channel.shape != [bk, bn] || b.channel.dtype != in_dtype)
        || side.iter().any(|s| s.channel.shape != [bm, bn])
        || ch_out.shape != [bm, bn]
    {
        return Err(MkgenError::Unsupported {
            detail: format!("`@{task_name}` mixes tile shapes or product dtypes"),
        });
    }

    Ok(TaskSpec {
        index,
        name: task_name,
        task_waits: load.task_waits,
        signals: store.signals,
        kind: TaskKind::Gemm(Box::new(GemmTaskSpec {
            grid,
            k_bound: cons.stream.bound,
            bm,
            bn,
            bk,
            in_dtype,
            accum_dtype: cons.stream.accum_dtype,
            out_dtype: ch_out.dtype,
            a,
            b,
            side,
            ch_out,
            row_sums: cons.stream.row_sums,
            epilogue: cons.epilogue,
            step_waits: load.step_waits,
            store_out: store.store_out,
            loader_warps: loader_cfg.warps(),
            loader_regs: loader_cfg.regs(),
            consumer_warps: consumer_cfg.warps(),
            consumer_regs: consumer_cfg.regs(),
            storer_warps: storer_cfg.warps(),
            storer_regs: storer_cfg.regs(),
        })),
    })
}

fn extract_structured_task(
    ctx: &Context,
    index: usize,
    task: TasksOp,
    buf_map: &HashMap<Value, BufRef>,
    event_map: &HashMap<Value, usize>,
    sym_set: &mut BTreeSet<String>,
) -> Result<TaskSpec, MkgenError> {
    let task_name = task.get_symbol_name(ctx).to_string();
    let grid_bounds = task
        .get_attr_grid(ctx)
        .ok_or_else(|| MkgenError::Unsupported {
            detail: format!("task `@{task_name}` missing grid attribute"),
        })?
        .bounds()
        .to_vec();
    for b in &grid_bounds {
        collect_bound_sym(b, sym_set);
    }

    let body = task.get_body_block(ctx);
    let mut task_vals: HashMap<Value, TaskValueKind> = HashMap::new();
    for g in 0..grid_bounds.len() {
        let arg = body.deref(ctx).get_argument(g);
        task_vals.insert(arg, TaskValueKind::GridCoord(g));
    }
    let num_opds = task.get_operation().deref(ctx).get_num_operands();
    for i in 0..num_opds {
        let outer_val = task.get_operation().deref(ctx).get_operand(i);
        let body_arg = body.deref(ctx).get_argument(grid_bounds.len() + i);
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

    let buf_of = |v: Value| -> Result<BufRef, MkgenError> {
        match task_vals.get(&v) {
            Some(&TaskValueKind::Buf(b)) => Ok(b),
            _ => Err(MkgenError::Unsupported {
                detail: format!("task `@{task_name}` references unknown buffer"),
            }),
        }
    };

    let mut task_waits = Vec::new();
    let mut signals = Vec::new();
    let mut kind: Option<TaskKind> = None;

    for op in body.iter(ctx) {
        if let Some(w) = Operation::get_op::<EventWaitOp>(op, ctx) {
            task_waits.push(extract_event_sync(
                w.event(ctx),
                &w.coord_operands(ctx),
                w.get_attr_coord(ctx),
                &task_vals,
                None,
            )?);
        } else if let Some(s) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(extract_event_sync(
                s.event(ctx),
                &s.coord_operands(ctx),
                s.get_attr_coord(ctx),
                &task_vals,
                None,
            )?);
        } else if let Some(g) = Operation::get_op::<GatherRowsOp>(op, ctx) {
            set_once(
                &mut kind,
                TaskKind::Gather(GatherTaskSpec {
                    grid_m: grid_bounds[0].clone(),
                    tile_m: g.tile_m(ctx),
                    table: buf_of(g.get_operand_table(ctx))?,
                    indices: buf_of(g.get_operand_indices(ctx))?,
                    out: buf_of(g.get_operand_out(ctx))?,
                }),
                "structured op",
                &task_name,
            )?;
        } else if let Some(a) = Operation::get_op::<DecodeAttnOp>(op, ctx) {
            let qk_norm = match (a.q_norm(ctx), a.k_norm(ctx)) {
                (Some(q), Some(k)) => Some((buf_of(q)?, buf_of(k)?)),
                _ => None,
            };
            set_once(
                &mut kind,
                TaskKind::Attention(AttentionTaskSpec {
                    grid_m: grid_bounds[0].clone(),
                    tile_m: a.tile_m(ctx),
                    config: a.config(ctx),
                    qkv: buf_of(a.qkv(ctx))?,
                    k_cache: buf_of(a.k_cache(ctx))?,
                    v_cache: buf_of(a.v_cache(ctx))?,
                    cos: buf_of(a.cos(ctx))?,
                    sin: buf_of(a.sin(ctx))?,
                    pos: buf_of(a.pos(ctx))?,
                    out: buf_of(a.out(ctx))?,
                    qk_norm,
                }),
                "structured op",
                &task_name,
            )?;
        } else if let Some(am) = Operation::get_op::<ArgmaxRowsOp>(op, ctx) {
            set_once(
                &mut kind,
                TaskKind::Argmax(ArgmaxTaskSpec {
                    grid_m: grid_bounds[0].clone(),
                    tile_m: am.tile_m(ctx),
                    logits: buf_of(am.get_operand_logits(ctx))?,
                    out: buf_of(am.get_operand_out(ctx))?,
                }),
                "structured op",
                &task_name,
            )?;
        } else if Operation::is_op::<YieldOp>(op, ctx) {
            // Expected unit yield terminator.
        } else {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "unexpected op `{}` in structured task `@{task_name}`",
                    Operation::get_opid(op, ctx)
                ),
            });
        }
    }

    let kind = kind.ok_or_else(|| MkgenError::Unsupported {
        detail: format!("structured task `@{task_name}` has no structured body op"),
    })?;

    Ok(TaskSpec {
        index,
        name: task_name,
        task_waits,
        signals,
        kind,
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
    stream: StreamLoop,
    /// Channels popped once, outside the stream loop.
    ch_side: Vec<usize>,
    ch_out: usize,
    epilogue: ScalarProgram,
}

/// Follows pages through the ops that hand them on, back to the channel they came from.
#[derive(Default)]
struct PageTracker(HashMap<Value, usize>);

impl PageTracker {
    /// Notes `op`'s effect if it pops, reads, waits for or releases pages. Returns whether
    /// it was such an op.
    fn visit(
        &mut self,
        ctx: &Context,
        op: Ptr<Operation>,
        role_vals: &HashMap<Value, TaskValueKind>,
    ) -> bool {
        if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx) {
            if let Some(&TaskValueKind::ChannelRx(ch)) = role_vals.get(&pop.get_operand_rx(ctx)) {
                self.0.insert(pop.get_result_page(ctx), ch);
            }
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            self.pass_on(read.get_operand_page(ctx), read.get_result_out_page(ctx));
        } else if Operation::is_op::<WaitOp>(op, ctx) {
            // Result `i` is operand `i + 1`; operand 0 is the token.
            let op_ref = op.deref(ctx);
            for i in 0..op_ref.get_num_results() {
                self.pass_on(op_ref.get_operand(i + 1), op_ref.get_result(i));
            }
        } else {
            return Operation::is_op::<ChReleaseOp>(op, ctx);
        }
        true
    }

    fn pass_on(&mut self, from: Value, to: Value) {
        if let Some(&ch) = self.0.get(&from) {
            self.0.insert(to, ch);
        }
    }

    fn channel(&self, page: Value) -> Option<usize> {
        self.0.get(&page).copied()
    }
}

/// Adds an elementwise tile op to `scope`. Returns `None` if the op or one of its operands
/// has no elementwise meaning there.
fn define_tile_math(ctx: &Context, scope: &mut ScalarBuilder, op: Ptr<Operation>) -> Option<()> {
    let res = op.deref(ctx).get_result(0);
    if let Some(b) = Operation::get_op::<TileBroadcastOp>(op, ctx) {
        // `[m] -> [m, n]`: one value per row, which every column of the row reads.
        let keeps_leading_dims = b.dims(ctx).iter().enumerate().all(|(i, &d)| i == d);
        return keeps_leading_dims.then(|| scope.alias(res, b.get_operand_input(ctx)))?;
    }
    let dtype = TileType::of_value(ctx, res).ok()?.dtype();
    let arg = |i| scope.get(op.deref(ctx).get_operand(i));
    let kind = if let Some(c) = Operation::get_op::<TileConstOp>(op, ctx) {
        ScalarKind::Const(c.value(ctx))
    } else if Operation::is_op::<TileCastOp>(op, ctx) {
        ScalarKind::Cast(arg(0)?)
    } else if Operation::is_op::<TileReluOp>(op, ctx) {
        ScalarKind::Relu(arg(0)?)
    } else if Operation::is_op::<TileSiluOp>(op, ctx) {
        ScalarKind::Silu(arg(0)?)
    } else if Operation::is_op::<TileRsqrtOp>(op, ctx) {
        ScalarKind::Rsqrt(arg(0)?)
    } else if Operation::is_op::<TileAddOp>(op, ctx) {
        ScalarKind::Add(arg(0)?, arg(1)?)
    } else if Operation::is_op::<TileMulOp>(op, ctx) {
        ScalarKind::Mul(arg(0)?, arg(1)?)
    } else {
        return None;
    };
    scope.define(res, kind, dtype);
    Some(())
}

/// Reads `@consumer`, which must have the shape documented on [`TaskSpec`].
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

    let mut zeros: Vec<Value> = Vec::new();
    let mut stream: Option<StreamLoop> = None;
    let mut pages = PageTracker::default();
    let mut ch_side: Vec<usize> = Vec::new();
    let mut scope = ScalarBuilder::default();
    let mut epilogue: Option<ScalarProgram> = None;
    let mut ch_out: Option<usize> = None;

    for op in role.get_entry_block(ctx).iter(ctx) {
        if let Some(z) = Operation::get_op::<TileZeroOp>(op, ctx) {
            zeros.push(z.get_result_res(ctx));
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            let info = extract_stream_loop(ctx, task_name, for_op, &role_vals)?;
            let for_ref = op.deref(ctx);
            if for_ref.operands().any(|init| !zeros.contains(&init)) {
                return Err(unsupported("accumulators must start from mkt.tile_zero"));
            }
            for (i, carried) in info.carried.iter().enumerate() {
                let input = match *carried {
                    Carried::Product(p) => p,
                    Carried::RowSum(s) => info.ch_b.len() + s,
                };
                scope.define(
                    for_ref.get_result(i),
                    ScalarKind::Input(input),
                    info.accum_dtype,
                );
            }
            set_once(&mut stream, info, "mkt.for", task_name)?;
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            let stream = stream
                .as_ref()
                .ok_or_else(|| unsupported("mkt.read_page before the stream loop"))?;
            let ch = pages
                .channel(read.get_operand_page(ctx))
                .ok_or_else(|| unsupported("mkt.read_page of an unknown page"))?;
            let side = ch_side.iter().position(|&c| c == ch).unwrap_or_else(|| {
                ch_side.push(ch);
                ch_side.len() - 1
            });
            let tile = read.get_result_tile(ctx);
            let dtype = TileType::of_value(ctx, tile)
                .map_err(|_| unsupported("mkt.read_page result is not mkt.tile"))?
                .dtype();
            let input = stream.ch_b.len() + stream.row_sums.len() + side;
            scope.define(tile, ScalarKind::Input(input), dtype);
            pages.visit(ctx, op, &role_vals);
        } else if let Some(write) = Operation::get_op::<WritePageOp>(op, ctx) {
            let program = scope
                .program(write.get_operand_tile(ctx))
                .ok_or_else(|| unsupported("mkt.write_page stores an unknown tile"))?;
            set_once(&mut epilogue, program, "mkt.write_page", task_name)?;
        } else if let Some(push) = Operation::get_op::<ChPushOp>(op, ctx) {
            if let Some(&TaskValueKind::ChannelTx(ch)) = role_vals.get(&push.get_operand_tx(ctx)) {
                set_once(&mut ch_out, ch, "output mkt.ch_push", task_name)?;
            }
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                unsupported(&format!(
                    "`{}` is not elementwise in the output tile",
                    Operation::get_opid(op, ctx)
                ))
            })?;
        } else if !(pages.visit(ctx, op, &role_vals)
            || Operation::is_op::<ChAcquireOp>(op, ctx)
            || Operation::is_op::<RoleEndOp>(op, ctx))
        {
            return Err(unsupported(&format!(
                "unsupported op `{}`",
                Operation::get_opid(op, ctx)
            )));
        }
    }

    Ok(ConsumerInfo {
        stream: stream.ok_or_else(|| unsupported("missing mkt.for"))?,
        ch_side,
        ch_out: ch_out.ok_or_else(|| unsupported("missing output mkt.ch_push"))?,
        epilogue: epilogue.ok_or_else(|| unsupported("missing mkt.write_page"))?,
    })
}

/// What a loop-carried tile accumulates.
#[derive(Clone, Copy)]
enum Carried {
    Product(usize),
    RowSum(usize),
}

/// The consumer's stream loop. Every carried tile is `acc += pop(A) @ pop(B_i)` or
/// `acc += sum over a row of f(pop(A))`.
struct StreamLoop {
    bound: BoundExpr,
    /// One entry per loop result.
    carried: Vec<Carried>,
    ch_a: usize,
    /// One channel per product.
    ch_b: Vec<usize>,
    row_sums: Vec<ScalarProgram>,
    accum_dtype: DType,
}

fn extract_stream_loop(
    ctx: &Context,
    task_name: &str,
    for_op: ForOp,
    role_vals: &HashMap<Value, TaskValueKind>,
) -> Result<StreamLoop, MkgenError> {
    let unsupported = |detail: &str| MkgenError::Unsupported {
        detail: format!("@consumer loop of `@{task_name}`: {detail}"),
    };
    let body = for_op.get_body_block(ctx);
    // Argument 0 is the step.
    let accums: Vec<Value> = body.deref(ctx).arguments().skip(1).collect();
    let position = |v: Value| accums.iter().position(|&a| a == v);

    let mut pages = PageTracker::default();
    let mut popped: Vec<usize> = Vec::new();
    let mut scope = ScalarBuilder::default();
    let mut ch_a: Option<usize> = None;
    let mut ch_b: Vec<usize> = Vec::new();
    let mut read_channels: Vec<usize> = Vec::new();
    let mut row_sums: Vec<ScalarProgram> = Vec::new();
    // The final value of each accumulator this step, with what it accumulates.
    let mut in_flight: HashMap<Value, (usize, Carried)> = HashMap::new();
    let mut done: HashMap<Value, (usize, Carried)> = HashMap::new();
    let mut yielded: Vec<Value> = Vec::new();

    for op in body.iter(ctx) {
        if let Some(mma) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
            let channel = |page| {
                pages
                    .channel(page)
                    .ok_or_else(|| unsupported("MMA operands must be popped in the same iteration"))
            };
            let a = channel(mma.get_operand_lhs(ctx))?;
            let b = channel(mma.get_operand_rhs(ctx))?;
            if *ch_a.get_or_insert(a) != a {
                return Err(unsupported("all products must share their left operand"));
            }
            let at = position(mma.get_operand_accum(ctx))
                .ok_or_else(|| unsupported("a product must add to a carried accumulator"))?;
            in_flight.insert(
                mma.get_result_out_accum(ctx),
                (at, Carried::Product(ch_b.len())),
            );
            ch_b.push(b);
            // Operands 0 and 1 come back as results 0 and 1.
            let op_ref = op.deref(ctx);
            for i in 0..2 {
                pages.pass_on(op_ref.get_operand(i), op_ref.get_result(i));
            }
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            let ch = pages
                .channel(read.get_operand_page(ctx))
                .ok_or_else(|| unsupported("mkt.read_page of an unknown page"))?;
            read_channels.push(ch);
            let tile = read.get_result_tile(ctx);
            let dtype = TileType::of_value(ctx, tile)
                .map_err(|_| unsupported("mkt.read_page result is not mkt.tile"))?
                .dtype();
            scope.define(tile, ScalarKind::Input(0), dtype);
            pages.visit(ctx, op, role_vals);
        } else if let Some(sum) = Operation::get_op::<TileReduceOp>(op, ctx) {
            let Combiner::Add = sum.combiner(ctx);
            let at = position(sum.get_operand_accum(ctx))
                .ok_or_else(|| unsupported("a row sum must add to a carried accumulator"))?;
            let map = scope
                .program(sum.get_operand_input(ctx))
                .ok_or_else(|| unsupported("a row sum must be elementwise in the left operand"))?;
            if sum.dims(ctx) != [1] || map.result_dtype() != DType::F32 {
                return Err(unsupported("only f32 sums along a row are supported"));
            }
            done.insert(
                sum.get_result_res(ctx),
                (at, Carried::RowSum(row_sums.len())),
            );
            row_sums.push(map);
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                unsupported(&format!(
                    "`{}` is not elementwise in the left operand",
                    Operation::get_opid(op, ctx)
                ))
            })?;
        } else if Operation::is_op::<YieldOp>(op, ctx) {
            yielded = op.deref(ctx).operands().collect();
        } else if pages.visit(ctx, op, role_vals) {
            let op_ref = op.deref(ctx);
            if Operation::is_op::<WaitOp>(op, ctx) {
                for i in 0..op_ref.get_num_results() {
                    if let Some(&acc) = in_flight.get(&op_ref.get_operand(i + 1)) {
                        done.insert(op_ref.get_result(i), acc);
                    }
                }
            } else if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx)
                && let Some(ch) = pages.channel(pop.get_result_page(ctx))
            {
                if popped.contains(&ch) {
                    return Err(unsupported("a channel is popped twice per step"));
                }
                popped.push(ch);
            }
        } else {
            return Err(unsupported(&format!(
                "unsupported op `{}`",
                Operation::get_opid(op, ctx)
            )));
        }
    }

    let ch_a = ch_a.ok_or_else(|| unsupported("missing mkt.mma_async"))?;
    if read_channels.iter().any(|&ch| ch != ch_a) {
        return Err(unsupported("only the left operand can be read as a tile"));
    }
    // A step that is computed but not carried on would silently disappear.
    let mut carried = Vec::with_capacity(accums.len());
    for (i, value) in yielded.iter().enumerate() {
        match done.get(value) {
            Some(&(at, what)) if at == i => carried.push(what),
            _ => return Err(unsupported("must add each step to its carried accumulator")),
        }
    }
    if carried.len() != ch_b.len() + row_sums.len() {
        return Err(unsupported("a product or row sum is not carried"));
    }

    let mut accum_dtype = None;
    for &acc in &accums {
        let dtype = TileType::of_value(ctx, acc)
            .map_err(|_| unsupported("accumulator is not mkt.tile"))?
            .dtype();
        if *accum_dtype.get_or_insert(dtype) != dtype {
            return Err(unsupported("accumulators have different dtypes"));
        }
    }
    Ok(StreamLoop {
        bound: for_op
            .get_attr_bound(ctx)
            .ok_or_else(|| unsupported("missing bound"))?
            .bound()
            .clone(),
        carried,
        ch_a,
        ch_b,
        row_sums,
        accum_dtype: accum_dtype.ok_or_else(|| unsupported("carries no accumulator"))?,
    })
}

struct LoaderInfo {
    task_waits: Vec<EventSyncSpec>,
    step_waits: Vec<EventSyncSpec>,
    /// Per channel: whether it is filled on every stream step, and from where.
    loads: HashMap<usize, (bool, TransferSpec)>,
}

fn extract_loader(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_vals: &HashMap<Value, TaskValueKind>,
) -> Result<LoaderInfo, MkgenError> {
    let role_vals = map_role_args(ctx, role, task_vals);
    let mut info = LoaderInfo {
        task_waits: Vec::new(),
        step_waits: Vec::new(),
        loads: HashMap::new(),
    };
    let mut stream: Option<ForOp> = None;
    for op in role.get_entry_block(ctx).iter(ctx) {
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            set_once(&mut stream, for_op, "mkt.for in @loader", task_name)?;
        } else if !Operation::is_op::<RoleEndOp>(op, ctx) {
            // The template runs everything outside the loop before it.
            if stream.is_some() {
                return Err(MkgenError::Unsupported {
                    detail: format!("@loader of `@{task_name}` does work after its mkt.for"),
                });
            }
            extract_loader_op(ctx, task_name, op, &role_vals, None, &mut info)?;
        }
    }
    let stream = stream.ok_or_else(|| MkgenError::Unsupported {
        detail: format!("@loader of `@{task_name}` missing mkt.for"),
    })?;
    let step = Some(stream.step_coord(ctx));
    for op in stream.get_body_block(ctx).iter(ctx) {
        if !Operation::is_op::<YieldOp>(op, ctx) {
            extract_loader_op(ctx, task_name, op, &role_vals, step, &mut info)?;
        }
    }
    Ok(info)
}

/// Reads one op of `@loader`: `step` is the loop coordinate, or `None` outside the loop.
fn extract_loader_op(
    ctx: &Context,
    task_name: &str,
    op: Ptr<Operation>,
    role_vals: &HashMap<Value, TaskValueKind>,
    step: Option<Value>,
    info: &mut LoaderInfo,
) -> Result<(), MkgenError> {
    let unsupported = |detail: String| MkgenError::Unsupported {
        detail: format!("@loader of `@{task_name}`: {detail}"),
    };
    if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
        let sync = extract_event_sync(
            wait.event(ctx),
            &wait.coord_operands(ctx),
            wait.get_attr_coord(ctx),
            role_vals,
            step,
        )?;
        match step {
            Some(_) => info.step_waits.push(sync),
            None => info.task_waits.push(sync),
        }
    } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
        let ch = load
            .page(ctx)
            .defining_op()
            .and_then(|def| Operation::get_op::<ChAcquireOp>(def, ctx))
            .and_then(|acq| role_vals.get(&acq.get_operand_tx(ctx)));
        let Some(&TaskValueKind::ChannelTx(ch)) = ch else {
            return Err(unsupported("load_async uses unknown page".to_string()));
        };
        // The TMA descriptor hard-wires a zero fill.
        if load.get_attr_pad(ctx).map(|a| a.fill()) != Some(PadFill::Zero) {
            return Err(unsupported("load_async must fill with zero".to_string()));
        }
        let spec = extract_transfer(
            ctx,
            load.gbuf(ctx),
            load.page(ctx),
            &load.coord_operands(ctx),
            load.get_attr_offset(ctx),
            role_vals,
            step,
        )?;
        if info.loads.insert(ch, (step.is_some(), spec)).is_some() {
            return Err(unsupported("more than one load_async per channel".into()));
        }
    } else if !(Operation::is_op::<ChAcquireOp>(op, ctx)
        || Operation::is_op::<ChPushAsyncOp>(op, ctx))
    {
        return Err(unsupported(format!(
            "unsupported op `{}`",
            Operation::get_opid(op, ctx)
        )));
    }
    Ok(())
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
            detail: "only 2D tile offsets are supported".to_string(),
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
