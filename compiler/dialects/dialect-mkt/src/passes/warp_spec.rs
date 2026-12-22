//! Stage B intra-SM warp specialization pass (`WarpSpecialize` /
//! `warp_specialize_graph`).
//!
//! Refines each unspecialized Stage-A [`TaskFamilyOp`] inside an [`MktGraphOp`]
//! into bounded FIFO [`ChannelOp`]s and isolated `@loader`, `@consumer`, and
//! `@storer` [`RoleOp`]s with linear SMEM pages and explicit async tokens
//! (Design Criteria 3, 4, 5, and 8).
//!
//! Idempotent: running `WarpSpecialize` on an already-specialized graph skips
//! specialized tasks and returns [`IRStatus::Unchanged`].

use std::collections::HashMap;

use common::TypeExt;
use pliron::{
    context::{Context, Ptr},
    ident, input_err_noloc,
    irbuild::IRStatus,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
    value::Value,
};
use thiserror::Error;

use crate::{
    attributes::{OobFill, RoleConfigAttr, RoleKind},
    ops::{
        ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp, EventSignalOp,
        EventWaitOp, ForOp, LoadAsyncOp, LoadTileOp, MktGraphOp, MmaAsyncOp, MmaOp, RoleEndOp,
        RoleOp, StoreAsyncOp, StoreTileOp, TaskFamilyOp, TileCastOp, TileReluOp, TileZeroOp,
        WaitOp, WritePageOp, YieldOp,
    },
    types::{PageType, TileType},
    verify::{is_task_warp_specialized, verify_mkt_graph},
};

// =======================================================================
// Configuration & Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WarpSpecErr {
    #[error("WarpSpecialize expects an mkt.graph op, got `{op_name}`")]
    NotAnMktGraphOp { op_name: String },
    #[error("warp specialization config `{field}` must be > 0, got {value}")]
    NonPositiveConfig { field: &'static str, value: u32 },
    #[error("unsupported Stage-A task structure for warp specialization: {detail}")]
    UnsupportedTaskShape { detail: &'static str },
}

/// Warp count and per-thread register budget for one [`RoleOp`] (Criteria 4 & 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleBudget {
    pub warps: u32,
    pub regs: u32,
}

impl RoleBudget {
    pub const fn new(warps: u32, regs: u32) -> Self {
        Self { warps, regs }
    }
}

/// Tunable intra-SM warp specialization parameters (Design Criterion 8).
///
/// Channel depths, warp counts, and per-thread register budgets stay explicit
/// parameters rather than constants baked into the pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpSpecConfig {
    /// FIFO page capacity for each `@loader → @consumer` input channel.
    pub input_channel_depth: u32,
    /// FIFO page capacity for each `@consumer → @storer` output channel.
    pub output_channel_depth: u32,
    /// Warp count and register budget for `@loader`.
    pub loader: RoleBudget,
    /// Warp count and register budget for `@consumer`.
    pub consumer: RoleBudget,
    /// Warp count and register budget for `@storer`.
    pub storer: RoleBudget,
}

impl Default for WarpSpecConfig {
    /// Hopper/Blackwell 1-loader / 8-consumer / 1-storer default (4-stage input
    /// FIFO, 2-stage output FIFO).
    fn default() -> Self {
        Self {
            input_channel_depth: 4,
            output_channel_depth: 2,
            loader: RoleBudget::new(1, 40),
            consumer: RoleBudget::new(8, 232),
            storer: RoleBudget::new(1, 40),
        }
    }
}

impl WarpSpecConfig {
    fn validate(&self) -> Result<()> {
        let checks = [
            ("input_channel_depth", self.input_channel_depth),
            ("output_channel_depth", self.output_channel_depth),
            ("loader.warps", self.loader.warps),
            ("loader.regs", self.loader.regs),
            ("consumer.warps", self.consumer.warps),
            ("consumer.regs", self.consumer.regs),
            ("storer.warps", self.storer.warps),
            ("storer.regs", self.storer.regs),
        ];
        for (field, value) in checks {
            if value == 0 {
                return input_err_noloc!(WarpSpecErr::NonPositiveConfig { field, value });
            }
        }
        Ok(())
    }
}

// =======================================================================
// Entry Point & Pliron Pass Wrapper
// =======================================================================

/// Refines every unspecialized Stage-A [`TaskFamilyOp`] in `graph` into Stage B
/// (`mkt.channel` + isolated `@loader`, `@consumer`, `@storer` roles) and
/// verifies the resulting graph against `T1–T5`.
pub fn warp_specialize_graph(
    ctx: &mut Context,
    graph: MktGraphOp,
    config: &WarpSpecConfig,
) -> Result<IRStatus> {
    config.validate()?;
    verify_mkt_graph(ctx, graph)?;

    let entry = graph.get_entry_block(ctx);
    let tasks: Vec<TaskFamilyOp> = entry
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<TaskFamilyOp>(op, ctx))
        .collect();

    let mut changed = false;
    for task in tasks {
        if is_task_warp_specialized(ctx, task) {
            continue;
        }
        specialize_task(ctx, task, config)?;
        changed = true;
    }

    verify_mkt_graph(ctx, graph)?;
    Ok(if changed {
        IRStatus::Changed
    } else {
        IRStatus::Unchanged
    })
}

/// Pliron [`Pass`] wrapper around [`warp_specialize_graph`].
#[derive(Debug, Default)]
pub struct WarpSpecialize {
    pub config: WarpSpecConfig,
}

impl WarpSpecialize {
    pub const fn new(config: WarpSpecConfig) -> Self {
        Self { config }
    }
}

impl Pass for WarpSpecialize {
    fn name(&self) -> &str {
        "warp-specialize-mkt"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let Some(graph) = Operation::get_op::<MktGraphOp>(op, ctx) else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(WarpSpecErr::NotAnMktGraphOp { op_name });
        };
        let mut result = PassResult::default();
        result.ir_changed = warp_specialize_graph(ctx, graph, &self.config)?;
        Ok(result)
    }
}

// =======================================================================
// Per-Task Stage-A → Stage-B Rewrite
// =======================================================================

struct CapturedArgs {
    operands: Vec<Value>,
    index: HashMap<Value, usize>,
}

impl CapturedArgs {
    fn new() -> Self {
        Self {
            operands: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn add(&mut self, v: Value) -> usize {
        if let Some(&idx) = self.index.get(&v) {
            return idx;
        }
        let idx = self.operands.len();
        self.index.insert(v, idx);
        self.operands.push(v);
        idx
    }
}

fn specialize_task(ctx: &mut Context, task: TaskFamilyOp, config: &WarpSpecConfig) -> Result<()> {
    let tbody = task.get_body_block(ctx);
    let top_ops: Vec<Ptr<Operation>> = tbody.deref(ctx).iter(ctx).collect();

    // Parse Stage-A structure:
    //   [task_waits..., tile_zero, for_op { step_waits..., loads..., mma, yield }, epilogue..., stores..., signals..., yield()]
    let mut task_waits: Vec<EventWaitOp> = Vec::new();
    let mut zero_op: Option<TileZeroOp> = None;
    let mut for_op: Option<ForOp> = None;
    let mut epilogue_ops: Vec<Ptr<Operation>> = Vec::new();
    let mut stores: Vec<StoreTileOp> = Vec::new();
    let mut signals: Vec<EventSignalOp> = Vec::new();
    let mut yield_op: Option<Ptr<Operation>> = None;

    for &op in &top_ops {
        if Operation::is_op::<YieldOp>(op, ctx) {
            yield_op = Some(op);
        } else if let Some(w) = Operation::get_op::<EventWaitOp>(op, ctx) {
            task_waits.push(w);
        } else if let Some(z) = Operation::get_op::<TileZeroOp>(op, ctx) {
            if zero_op.is_some() {
                return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
                    detail: "multiple tile_zero accumulators are not supported in Hero 1",
                });
            }
            zero_op = Some(z);
        } else if let Some(f) = Operation::get_op::<ForOp>(op, ctx) {
            if for_op.is_some() {
                return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
                    detail: "multiple stream loops in one task are not supported in Hero 1",
                });
            }
            for_op = Some(f);
        } else if Operation::is_op::<TileCastOp>(op, ctx) || Operation::is_op::<TileReluOp>(op, ctx)
        {
            epilogue_ops.push(op);
        } else if let Some(s) = Operation::get_op::<StoreTileOp>(op, ctx) {
            stores.push(s);
        } else if let Some(sig) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(sig);
        } else {
            return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
                detail: "unexpected Stage-A op at task top level",
            });
        }
    }

    let Some(zero) = zero_op else {
        return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
            detail: "Stage-A task missing tile_zero accumulator",
        });
    };
    let Some(loop_op) = for_op else {
        return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
            detail: "Stage-A task missing mkt.for stream loop",
        });
    };
    let Some(tail_yield) = yield_op else {
        return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
            detail: "Stage-A task missing mkt.yield ()",
        });
    };

    // Inspect `ForOp` body.
    let loop_bound = loop_op
        .get_attr_bound(ctx)
        .expect("verified ForOp has bound")
        .bound()
        .clone();
    let old_step = loop_op.step_coord(ctx);
    let fb = loop_op.get_body_block(ctx);

    let mut step_waits: Vec<EventWaitOp> = Vec::new();
    let mut loads: Vec<LoadTileOp> = Vec::new();
    let mut mma_op: Option<MmaOp> = None;

    for op in fb.deref(ctx).iter(ctx) {
        if Operation::is_op::<YieldOp>(op, ctx) {
            continue;
        }
        if let Some(w) = Operation::get_op::<EventWaitOp>(op, ctx) {
            step_waits.push(w);
        } else if let Some(ld) = Operation::get_op::<LoadTileOp>(op, ctx) {
            loads.push(ld);
        } else if let Some(mma) = Operation::get_op::<MmaOp>(op, ctx) {
            if mma_op.is_some() {
                return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
                    detail: "multiple mkt.mma ops inside one stream loop",
                });
            }
            mma_op = Some(mma);
        } else {
            return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
                detail: "unexpected op inside Stage-A mkt.for",
            });
        }
    }

    let Some(mma) = mma_op else {
        return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
            detail: "Stage-A mkt.for missing mkt.mma",
        });
    };
    let mma_lhs_val = mma.get_operand_lhs(ctx);
    let mma_rhs_val = mma.get_operand_rhs(ctx);
    let lhs_load_idx = loads
        .iter()
        .position(|ld| ld.get_result_tile(ctx) == mma_lhs_val)
        .ok_or_else(|| {
            pliron::input_error_noloc!(WarpSpecErr::UnsupportedTaskShape {
                detail: "mkt.mma lhs must come directly from mkt.load_tile",
            })
        })?;
    let rhs_load_idx = loads
        .iter()
        .position(|ld| ld.get_result_tile(ctx) == mma_rhs_val)
        .ok_or_else(|| {
            pliron::input_error_noloc!(WarpSpecErr::UnsupportedTaskShape {
                detail: "mkt.mma rhs must come directly from mkt.load_tile",
            })
        })?;

    // The consumer rebuilds `acc = zero; for { acc += lhs * rhs }`. Anything else the
    // Stage-A loop could say must be refused here, or it would be silently lost.
    let accumulates = {
        let for_ref = loop_op.get_operation().deref(ctx);
        let tail = fb.deref(ctx).get_tail().expect("verified ForOp has yield");
        for_ref.get_num_operands() == 1
            && for_ref.get_operand(0) == zero.get_result_res(ctx)
            && mma.get_operand_accum(ctx) == fb.deref(ctx).get_argument(1)
            && tail.deref(ctx).get_operand(0) == mma.get_result_res(ctx)
    };
    if !accumulates {
        return input_err_noloc!(WarpSpecErr::UnsupportedTaskShape {
            detail: "stream loop must accumulate one mkt.mma from tile_zero and yield it",
        });
    }
    let old_for_res = loop_op.get_operation().deref(ctx).get_result(0);

    // -------------------------------------------------------------------
    // 1. Emit Stage-B `mkt.channel`s (inserted before `tail_yield`).
    // -------------------------------------------------------------------
    let mut in_channels: Vec<(Value, Value)> = Vec::with_capacity(loads.len());
    for &ld in &loads {
        let (shape, dtype) = {
            let t = TileType::of_value(ctx, ld.get_result_tile(ctx))?;
            (t.shape().to_vec(), t.dtype())
        };
        let page_ty = PageType::get(ctx, shape, dtype);
        let ch = ChannelOp::new(ctx, config.input_channel_depth, page_ty)?;
        ch.get_operation().insert_before(ctx, tail_yield);
        in_channels.push((ch.get_result_tx(ctx), ch.get_result_rx(ctx)));
    }

    let mut out_channels: Vec<(Value, Value)> = Vec::with_capacity(stores.len());
    for &st in &stores {
        let (shape, dtype) = {
            let t = TileType::of_value(ctx, st.tile(ctx))?;
            (t.shape().to_vec(), t.dtype())
        };
        let page_ty = PageType::get(ctx, shape, dtype);
        let ch = ChannelOp::new(ctx, config.output_channel_depth, page_ty)?;
        ch.get_operation().insert_before(ctx, tail_yield);
        out_channels.push((ch.get_result_tx(ctx), ch.get_result_rx(ctx)));
    }

    // -------------------------------------------------------------------
    // 2. Emit `@loader` RoleOp.
    // -------------------------------------------------------------------
    let mut loader_caps = CapturedArgs::new();
    for &w in &task_waits {
        loader_caps.add(w.event(ctx));
        for c in w.coord_operands(ctx) {
            loader_caps.add(c);
        }
    }
    for &w in &step_waits {
        loader_caps.add(w.event(ctx));
        for c in w.coord_operands(ctx) {
            if c != old_step {
                loader_caps.add(c);
            }
        }
    }
    for &ld in &loads {
        loader_caps.add(ld.gbuf(ctx));
        for c in ld.coord_operands(ctx) {
            if c != old_step {
                loader_caps.add(c);
            }
        }
    }
    let loader_tx_indices: Vec<usize> = in_channels
        .iter()
        .map(|&(tx, _)| loader_caps.add(tx))
        .collect();

    let loader_role = RoleOp::new(
        ctx,
        ident!("loader"),
        RoleConfigAttr::new(RoleKind::Loader, config.loader.warps, config.loader.regs),
        loader_caps.operands.clone(),
    )?;
    loader_role.get_operation().insert_before(ctx, tail_yield);
    {
        let lb = loader_role.get_entry_block(ctx);
        let map_loader = |ctx: &Context, v: Value, step_opt: Option<Value>| -> Value {
            if v == old_step {
                return step_opt.expect("step coord inside loop");
            }
            lb.deref(ctx).get_argument(loader_caps.index[&v])
        };

        for &w in &task_waits {
            let ev = map_loader(ctx, w.event(ctx), None);
            let coords: Vec<Value> = w
                .coord_operands(ctx)
                .into_iter()
                .map(|c| map_loader(ctx, c, None))
                .collect();
            let coord_attr = w.get_attr_coord(ctx).expect("verified EventWaitOp");
            EventWaitOp::new(ctx, ev, coords, coord_attr)?
                .get_operation()
                .insert_at_back(lb, ctx);
        }

        let l_for = ForOp::new(ctx, loop_bound.clone(), vec![])?;
        l_for.get_operation().insert_at_back(lb, ctx);
        let lfb = l_for.get_body_block(ctx);
        let l_step = l_for.step_coord(ctx);

        for &w in &step_waits {
            let ev = map_loader(ctx, w.event(ctx), Some(l_step));
            let coords: Vec<Value> = w
                .coord_operands(ctx)
                .into_iter()
                .map(|c| map_loader(ctx, c, Some(l_step)))
                .collect();
            let coord_attr = w.get_attr_coord(ctx).expect("verified EventWaitOp");
            EventWaitOp::new(ctx, ev, coords, coord_attr)?
                .get_operation()
                .insert_at_back(lfb, ctx);
        }

        for (i, &ld) in loads.iter().enumerate() {
            let tx_arg = lb.deref(ctx).get_argument(loader_tx_indices[i]);
            let gbuf_arg = map_loader(ctx, ld.gbuf(ctx), Some(l_step));
            let coords: Vec<Value> = ld
                .coord_operands(ctx)
                .into_iter()
                .map(|c| map_loader(ctx, c, Some(l_step)))
                .collect();
            let offset = ld.get_attr_offset(ctx).expect("verified LoadTileOp");
            let oob = ld
                .get_attr_oob(ctx)
                .map(|a| a.fill())
                .unwrap_or(OobFill::Zero);

            let acq = ChAcquireOp::new(ctx, tx_arg)?;
            acq.get_operation().insert_at_back(lfb, ctx);
            let acq_p = acq.get_result_page(ctx);
            let ld_async = LoadAsyncOp::new(ctx, gbuf_arg, acq_p, coords, offset, oob)?;
            ld_async.get_operation().insert_at_back(lfb, ctx);
            let ld_p = ld_async.get_result_page(ctx);
            let ld_t = ld_async.get_result_token(ctx);
            ChPushAsyncOp::new(ctx, tx_arg, ld_p, ld_t)?
                .get_operation()
                .insert_at_back(lfb, ctx);
        }

        YieldOp::new(ctx, vec![])
            .get_operation()
            .insert_at_back(lfb, ctx);
        RoleEndOp::new(ctx).get_operation().insert_at_back(lb, ctx);
    }

    // -------------------------------------------------------------------
    // 3. Emit `@consumer` RoleOp.
    // -------------------------------------------------------------------
    let mut cons_operands: Vec<Value> = Vec::with_capacity(in_channels.len() + out_channels.len());
    for &(_, rx) in &in_channels {
        cons_operands.push(rx);
    }
    let cons_tx_offset = cons_operands.len();
    for &(tx_out, _) in &out_channels {
        cons_operands.push(tx_out);
    }

    let consumer_role = RoleOp::new(
        ctx,
        ident!("consumer"),
        RoleConfigAttr::new(
            RoleKind::Consumer,
            config.consumer.warps,
            config.consumer.regs,
        ),
        cons_operands,
    )?;
    consumer_role.get_operation().insert_before(ctx, tail_yield);
    {
        let cb = consumer_role.get_entry_block(ctx);
        let acc_tile_ty = {
            let t = TileType::of_value(ctx, zero.get_result_res(ctx))?;
            TileType::get(ctx, t.shape().to_vec(), t.dtype())
        };
        let c_zero = TileZeroOp::new(ctx, acc_tile_ty);
        c_zero.get_operation().insert_at_back(cb, ctx);
        let c_acc_init = c_zero.get_result_res(ctx);

        let c_for = ForOp::new(ctx, loop_bound, vec![c_acc_init])?;
        c_for.get_operation().insert_at_back(cb, ctx);
        let cfb = c_for.get_body_block(ctx);
        let c_acc_iter = cfb.deref(ctx).get_argument(1);

        let mut popped_pages: Vec<(Value, Value)> = Vec::with_capacity(in_channels.len());
        for i in 0..in_channels.len() {
            let rx_arg = cb.deref(ctx).get_argument(i);
            let pop = ChPopOp::new(ctx, rx_arg)?;
            pop.get_operation().insert_at_back(cfb, ctx);
            popped_pages.push((rx_arg, pop.get_result_page(ctx)));
        }

        let lhs_page = popped_pages[lhs_load_idx].1;
        let rhs_page = popped_pages[rhs_load_idx].1;
        let mma_async = MmaAsyncOp::new(ctx, lhs_page, rhs_page, c_acc_iter)?;
        mma_async.get_operation().insert_at_back(cfb, ctx);
        let m_lhs = mma_async.get_result_out_lhs(ctx);
        let m_rhs = mma_async.get_result_out_rhs(ctx);
        let m_acc = mma_async.get_result_out_accum(ctx);
        let m_tok = mma_async.get_result_token(ctx);

        let wait = WaitOp::new(ctx, m_tok, vec![m_lhs, m_rhs, m_acc])?;
        wait.get_operation().insert_at_back(cfb, ctx);
        let w_lhs = wait.get_operation().deref(ctx).get_result(0);
        let w_rhs = wait.get_operation().deref(ctx).get_result(1);
        let w_acc = wait.get_operation().deref(ctx).get_result(2);

        // Release every popped page (handling lhs/rhs from wait, plus any extra inputs).
        for (i, &(rx_arg, p_orig)) in popped_pages.iter().enumerate() {
            let p_done = if i == lhs_load_idx {
                w_lhs
            } else if i == rhs_load_idx {
                w_rhs
            } else {
                p_orig
            };
            ChReleaseOp::new(ctx, rx_arg, p_done)?
                .get_operation()
                .insert_at_back(cfb, ctx);
        }

        YieldOp::new(ctx, vec![w_acc])
            .get_operation()
            .insert_at_back(cfb, ctx);

        // Replay epilogue ops inside `@consumer`.
        let mut cons_val_map: HashMap<Value, Value> = HashMap::new();
        cons_val_map.insert(old_for_res, c_for.get_operation().deref(ctx).get_result(0));
        let rebuilt = |map: &HashMap<Value, Value>, v: Value| {
            map.get(&v).copied().ok_or_else(|| {
                pliron::input_error_noloc!(WarpSpecErr::UnsupportedTaskShape {
                    detail: "epilogue and stores may only use the accumulated tile",
                })
            })
        };
        for &ep_op in &epilogue_ops {
            if let Some(cast) = Operation::get_op::<TileCastOp>(ep_op, ctx) {
                let src = rebuilt(&cons_val_map, cast.get_operand_input(ctx))?;
                let dst_dtype = TileType::of_value(ctx, cast.get_result_res(ctx))?.dtype();
                let new_cast = TileCastOp::new(ctx, src, dst_dtype)?;
                new_cast.get_operation().insert_at_back(cb, ctx);
                cons_val_map.insert(cast.get_result_res(ctx), new_cast.get_result_res(ctx));
            } else if let Some(relu) = Operation::get_op::<TileReluOp>(ep_op, ctx) {
                let src = rebuilt(&cons_val_map, relu.get_operand_input(ctx))?;
                let new_relu = TileReluOp::new(ctx, src)?;
                new_relu.get_operation().insert_at_back(cb, ctx);
                cons_val_map.insert(relu.get_result_res(ctx), new_relu.get_result_res(ctx));
            }
        }

        // Write each output tile into an output channel page and push to `@storer`.
        for (j, &st) in stores.iter().enumerate() {
            let tx_out_arg = cb.deref(ctx).get_argument(cons_tx_offset + j);
            let tile_val = rebuilt(&cons_val_map, st.tile(ctx))?;
            let acq = ChAcquireOp::new(ctx, tx_out_arg)?;
            acq.get_operation().insert_at_back(cb, ctx);
            let acq_p = acq.get_result_page(ctx);
            let wp = WritePageOp::new(ctx, tile_val, acq_p)?;
            wp.get_operation().insert_at_back(cb, ctx);
            let wp_p = wp.get_result_out_page(ctx);
            ChPushOp::new(ctx, tx_out_arg, wp_p)?
                .get_operation()
                .insert_at_back(cb, ctx);
        }

        RoleEndOp::new(ctx).get_operation().insert_at_back(cb, ctx);
    }

    // -------------------------------------------------------------------
    // 4. Emit `@storer` RoleOp.
    // -------------------------------------------------------------------
    let mut storer_caps = CapturedArgs::new();
    for &st in &stores {
        storer_caps.add(st.gbuf(ctx));
        for c in st.coord_operands(ctx) {
            storer_caps.add(c);
        }
    }
    for &sig in &signals {
        storer_caps.add(sig.event(ctx));
        for c in sig.coord_operands(ctx) {
            storer_caps.add(c);
        }
    }
    let storer_rx_indices: Vec<usize> = out_channels
        .iter()
        .map(|&(_, rx_out)| storer_caps.add(rx_out))
        .collect();

    let storer_role = RoleOp::new(
        ctx,
        ident!("storer"),
        RoleConfigAttr::new(RoleKind::Storer, config.storer.warps, config.storer.regs),
        storer_caps.operands.clone(),
    )?;
    storer_role.get_operation().insert_before(ctx, tail_yield);
    {
        let sb = storer_role.get_entry_block(ctx);
        let map_storer = |ctx: &Context, v: Value| -> Value {
            sb.deref(ctx).get_argument(storer_caps.index[&v])
        };

        for (j, &st) in stores.iter().enumerate() {
            let rx_arg = sb.deref(ctx).get_argument(storer_rx_indices[j]);
            let gbuf_arg = map_storer(ctx, st.gbuf(ctx));
            let coords: Vec<Value> = st
                .coord_operands(ctx)
                .into_iter()
                .map(|c| map_storer(ctx, c))
                .collect();
            let offset = st.get_attr_offset(ctx).expect("verified StoreTileOp");

            let pop = ChPopOp::new(ctx, rx_arg)?;
            pop.get_operation().insert_at_back(sb, ctx);
            let pop_p = pop.get_result_page(ctx);
            let st_async = StoreAsyncOp::new(ctx, pop_p, gbuf_arg, coords, offset)?;
            st_async.get_operation().insert_at_back(sb, ctx);
            let st_t = st_async.get_result_token(ctx);
            let st_p = st_async.get_result_page(ctx);
            let wt = WaitOp::new(ctx, st_t, vec![st_p])?;
            wt.get_operation().insert_at_back(sb, ctx);
            let wt_p = wt.get_operation().deref(ctx).get_result(0);
            ChReleaseOp::new(ctx, rx_arg, wt_p)?
                .get_operation()
                .insert_at_back(sb, ctx);
        }

        for &sig in &signals {
            let ev_arg = map_storer(ctx, sig.event(ctx));
            let coords: Vec<Value> = sig
                .coord_operands(ctx)
                .into_iter()
                .map(|c| map_storer(ctx, c))
                .collect();
            let coord_attr = sig.get_attr_coord(ctx).expect("verified EventSignalOp");
            EventSignalOp::new(ctx, ev_arg, coords, coord_attr)?
                .get_operation()
                .insert_at_back(sb, ctx);
        }

        RoleEndOp::new(ctx).get_operation().insert_at_back(sb, ctx);
    }

    // -------------------------------------------------------------------
    // 5. Erase the replaced Stage-A ops (reverse order so uses are gone first).
    // -------------------------------------------------------------------
    for &op in top_ops.iter().rev() {
        if op != tail_yield {
            Operation::erase(op, ctx);
        }
    }

    Ok(())
}

// =======================================================================
// Hero 1 End-to-End Pipeline Tests (`mkg → mkf → mks → mkt A → mkt B`)
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        attributes::{BoundExpr, DimTrigger},
        ops::{AllocaOp, EventFamilyOp, MktGraphOp, TaskFamilyOp},
        passes::lower_mks::lower_mks_to_mkt,
    };
    use common::{DType, Device, Dim};
    use dialect_mkf::passes::{FuseKernels, LowerMkgToMkf};
    use dialect_mkg::{
        ops::{GraphOp, MatmulOp, ReluOp},
        types::TensorType,
    };
    use dialect_mks::{ScheduleConfig, ScheduleKernels};
    use pliron::{
        combine::Parser,
        ident,
        parsable::state_stream_from_iterator,
        pass::{AnalysisManager, Pass, Passes},
        printable::Printable,
    };
    use rstest::rstest;

    /// Builds Hero 1 `mkg.graph @mlp`: `MatMul(X, W1) → ReLU → MatMul(_, W2)`
    /// over symbolic batch `B` and `4096` hidden/output features.
    fn build_hero1_mkg(ctx: &mut Context) -> GraphOp {
        let gpu0 = Device::Gpu(0);
        let x_ty = TensorType::get(
            ctx,
            vec![Dim::sym("B"), Dim::Static(4096)],
            DType::F16,
            gpu0,
        );
        let w_ty = TensorType::get(
            ctx,
            vec![Dim::Static(4096), Dim::Static(4096)],
            DType::F16,
            gpu0,
        );

        let graph = GraphOp::new(
            ctx,
            ident!("mlp"),
            vec![x_ty.into(), w_ty.into(), w_ty.into()],
        )
        .unwrap();
        let entry = graph.get_entry_block(ctx);
        let x = entry.deref(ctx).get_argument(0);
        let w1 = entry.deref(ctx).get_argument(1);
        let w2 = entry.deref(ctx).get_argument(2);

        let mm1 = MatmulOp::new(ctx, x, w1, DType::F16).unwrap();
        mm1.get_operation().insert_at_back(entry, ctx);
        let relu = ReluOp::new(ctx, mm1.get_result_res(ctx)).unwrap();
        relu.get_operation().insert_at_back(entry, ctx);
        let mm2 = MatmulOp::new(ctx, relu.get_result_res(ctx), w2, DType::F16).unwrap();
        mm2.get_operation().insert_at_back(entry, ctx);
        let out = mm2.get_result_res(ctx);
        graph.set_output(ctx, vec![out]).unwrap();
        graph
    }

    fn roundtrip_and_verify(ctx: &mut Context, graph: MktGraphOp) -> MktGraphOp {
        verify_mkt_graph(ctx, graph).unwrap();
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed_op = {
            let mut stream = state_stream_from_iterator(
                printed.chars(),
                pliron::parsable::State::new(ctx, pliron::location::Source::InMemory),
            );
            Operation::top_level_parser()
                .parse_stream(&mut stream)
                .into_result()
                .unwrap_or_else(|e| {
                    panic!("failed to parse printed mkt.graph:\n{printed}\nerr: {e:?}")
                })
                .0
        };
        let parsed = Operation::get_op::<MktGraphOp>(parsed_op, ctx).expect("mkt.graph");
        verify_mkt_graph(ctx, parsed).unwrap();
        parsed
    }

    /// Full Hero 1 pipeline test covering both `stream_step` and `task` wait
    /// modes:
    /// `mkg → LowerMkgToMkf → FuseKernels → ScheduleKernels → lower_mks_to_mkt
    ///  → verify Stage A → print/parse/verify → WarpSpecialize
    ///  → verify Stage B → print/parse/verify → idempotent second run`.
    #[rstest]
    #[case::stream_step(true, vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)], BoundExpr::Static(32))]
    #[case::task_wait(false, vec![DimTrigger::Uniform(1), DimTrigger::Uniform(32)], BoundExpr::Static(1))]
    fn hero1_end_to_end_stage_a_and_stage_b(
        #[case] enable_stream_step_wait: bool,
        #[case] expected_triggers: Vec<DimTrigger>,
        #[case] expected_ev_dim1: BoundExpr,
    ) {
        let mut ctx = Context::new();
        let mkg = build_hero1_mkg(&mut ctx);

        let sched_cfg = ScheduleConfig {
            enable_stream_step_wait,
            ..ScheduleConfig::default()
        };
        let mut pipeline = Passes::default();
        pipeline.add_pass(LowerMkgToMkf::default());
        pipeline.add_pass(FuseKernels);
        pipeline.add_pass(ScheduleKernels::new(sched_cfg));
        let mut analyses = AnalysisManager::default();
        pipeline
            .run(mkg.get_operation(), &mut ctx, &mut analyses)
            .unwrap();

        // Stage A: lower `mks` → unspecialized `mkt.graph` + verify + round-trip.
        let stage_a = lower_mks_to_mkt(&mut ctx, mkg).unwrap();
        let stage_a_rt = roundtrip_and_verify(&mut ctx, stage_a);

        // Verify exact Stage-A structure: 1 intermediate HBM buffer, 1 Event family,
        // 2 unspecialized Task families.
        let entry_a = stage_a_rt.get_entry_block(&ctx);
        let allocs: Vec<AllocaOp> = entry_a
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| Operation::get_op::<AllocaOp>(op, &ctx))
            .collect();
        let events: Vec<EventFamilyOp> = entry_a
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| Operation::get_op::<EventFamilyOp>(op, &ctx))
            .collect();
        let tasks_a: Vec<TaskFamilyOp> = entry_a
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| Operation::get_op::<TaskFamilyOp>(op, &ctx))
            .collect();
        assert_eq!(allocs.len(), 1, "Hero 1 has 1 intermediate HBM buffer H");
        assert_eq!(events.len(), 1, "Hero 1 has 1 cross-SM Event family");
        assert_eq!(tasks_a.len(), 2, "Hero 1 has 2 fused Task families");
        assert!(tasks_a.iter().all(|&t| !is_task_warp_specialized(&ctx, t)));

        // Check Event triggers and bounds match `stream_step` vs `task` wait.
        let triggers = events[0]
            .get_attr_triggers(&ctx)
            .unwrap()
            .triggers()
            .to_vec();
        assert_eq!(triggers, expected_triggers);
        let ev_ty =
            crate::types::EventType::of_value(&ctx, events[0].get_result_event(&ctx)).unwrap();
        assert_eq!(
            ev_ty.bounds(),
            &[BoundExpr::cdiv_sym("B", 128), expected_ev_dim1]
        );
        drop(ev_ty);

        // Stage B: WarpSpecialize + verify + round-trip.
        let mut ws = WarpSpecialize::new(WarpSpecConfig::default());
        let res = ws
            .run(stage_a_rt.get_operation(), &mut ctx, &mut analyses)
            .unwrap();
        assert_eq!(res.ir_changed, IRStatus::Changed);

        let stage_b_rt = roundtrip_and_verify(&mut ctx, stage_a_rt);
        let tasks_b: Vec<TaskFamilyOp> = stage_b_rt
            .get_entry_block(&ctx)
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| Operation::get_op::<TaskFamilyOp>(op, &ctx))
            .collect();
        assert_eq!(tasks_b.len(), 2);
        assert!(tasks_b.iter().all(|&t| is_task_warp_specialized(&ctx, t)));

        // Idempotency: a second run of WarpSpecialize returns Unchanged.
        let res2 = ws
            .run(stage_b_rt.get_operation(), &mut ctx, &mut analyses)
            .unwrap();
        assert_eq!(res2.ir_changed, IRStatus::Unchanged);
    }

    #[test]
    fn warp_spec_rejects_zero_config_parameter() {
        let mut ctx = Context::new();
        let mkg = build_hero1_mkg(&mut ctx);
        let mut pipeline = Passes::default();
        pipeline.add_pass(LowerMkgToMkf::default());
        pipeline.add_pass(FuseKernels);
        pipeline.add_pass(ScheduleKernels::default());
        let mut analyses = AnalysisManager::default();
        pipeline
            .run(mkg.get_operation(), &mut ctx, &mut analyses)
            .unwrap();

        let stage_a = lower_mks_to_mkt(&mut ctx, mkg).unwrap();
        let bad_cfg = WarpSpecConfig {
            input_channel_depth: 0,
            ..WarpSpecConfig::default()
        };
        let err = warp_specialize_graph(&mut ctx, stage_a, &bad_cfg).unwrap_err();
        assert!(err.to_string().contains("must be > 0"), "{err}");
    }

    /// Catches rebuilding the consumer from a template when the Stage-A loop yields
    /// its incoming accumulator, i.e. computes zero.
    #[test]
    fn warp_spec_rejects_loop_that_drops_the_product() {
        let ctx = &mut Context::new();
        let text = include_str!("../verify/testdata/two_layer.mkt")
            .replace("mkt.yield (next)", "mkt.yield (acc)");
        let op = {
            let mut stream = state_stream_from_iterator(
                text.chars(),
                pliron::parsable::State::new(ctx, pliron::location::Source::InMemory),
            );
            let parsed = Operation::top_level_parser().parse_stream(&mut stream);
            parsed.into_result().expect("fixture parses").0
        };
        let graph = Operation::get_op::<MktGraphOp>(op, ctx).expect("mkt.graph");
        verify_mkt_graph(ctx, graph).expect("safe, just not a matmul");

        let err = warp_specialize_graph(ctx, graph, &WarpSpecConfig::default()).unwrap_err();
        assert!(matches!(
            err.err.downcast_ref::<WarpSpecErr>(),
            Some(WarpSpecErr::UnsupportedTaskShape { .. })
        ));
    }
}
