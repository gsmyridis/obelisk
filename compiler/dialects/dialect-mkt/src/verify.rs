//! Target-neutral static safety & progress verifiers for `mkt` (`verify_mkt_graph`).
//!
//! Enforces Design Criteria 3, 4, and 5 across both Stage A (inter-SM tGraph)
//! and Stage B (intra-SM warp-specialized roles, channels, linear pages, and
//! explicit async tokens) in `O(ops + channels + events)` without an SMT solver:
//!
//! - **T1:** Graph structure, role isolation, channel endpoint exclusivity
//!   (`tx` → 1 role, `rx` → 1 different role), and no half-specialized Tasks.
//! - **T2:** Linearity (`num_uses == 1`) and ownership provenance for every
//!   `mkt.page` and `mkt.token`.
//! - **T3:** Synchronous Dataflow (SDF) push/pop rate equality and peak live
//!   page count `<= channel.depth` (self-deadlock freedom).
//! - **T4:** Acyclic cross-SM Event DAG, exact algebraic trigger-count
//!   verification (including `WithTail`), store-wait-before-signal ordering,
//!   and wait-before-load ordering on gated HBM buffers.
//! - **T5:** Static positive dimensions, warp counts, register budgets,
//!   strides, and divisors (delegated to op/type/attribute verifiers).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use common::TypeExt;
use pliron::{
    basic_block::BasicBlock,
    common_traits::Verify,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    location::Location,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{BoundExpr, DimTrigger, EventCoordEntry},
    ops::{
        AllocaOp, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp,
        EventFamilyOp, EventSignalOp, EventWaitOp, ForOp, LoadAsyncOp, LoadTileOp, MktGraphOp,
        MmaAsyncOp, MmaOp, RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, TaskFamilyOp, TileCastOp,
        TileReluOp, TileZeroOp, WaitOp, WritePageOp, YieldOp,
    },
    types::{ChannelRxType, ChannelTxType, PageType, TokenType, is_linear_type},
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MktVerifyErr {
    // -- T1 --
    #[error("T1: unexpected op `{op_name}` directly inside mkt.graph")]
    UnexpectedGraphOp { op_name: String },
    #[error("T1: mkt.task_family mixes Stage-A ops with Stage-B channels/roles")]
    MixedTaskSpecialization,
    #[error("T1: unexpected op `{op_name}` inside Stage-A mkt.task_family")]
    UnexpectedStageAOp { op_name: String },
    #[error("T1: unexpected op `{op_name}` inside Stage-B mkt.role")]
    UnexpectedStageBOp { op_name: String },
    #[error("T1: mkt.channel `{endpoint}` must be passed to exactly one mkt.role (found {uses})")]
    ChannelEndpointNotExclusive { endpoint: &'static str, uses: usize },
    #[error("T1: mkt.channel tx and rx cannot belong to the same mkt.role")]
    ChannelSelfLoop,

    // -- T2 --
    #[error("T2: linear `{kind}` result of `{op_name}` is leaked (0 uses)")]
    LeakedLinearValue { op_name: String, kind: &'static str },
    #[error("T2: linear `{kind}` result of `{op_name}` is used {uses} times (must be 1)")]
    DoubleUsedLinearValue {
        op_name: String,
        kind: &'static str,
        uses: usize,
    },
    #[error("T2: `{op_name}` used a page with invalid lifecycle state ({detail})")]
    InvalidPageLifecycle {
        op_name: &'static str,
        detail: &'static str,
    },
    #[error("T2: `{op_name}` pushed/released a page onto the wrong channel endpoint")]
    PageChannelMismatch { op_name: &'static str },
    #[error("T2: linear mkt.token can only be consumed by mkt.wait or mkt.ch_push_async")]
    InvalidTokenConsumer,

    // -- T3 --
    #[error("T3: mkt.channel static push rate does not match pop rate")]
    ChannelRateMismatch,
    #[error(
        "T3: role holds {live} simultaneously live pages from channel of depth {depth} (self-deadlock)"
    )]
    ChannelCapacityExceeded { live: u32, depth: u32 },

    // -- T4 --
    #[error("T4: cross-SM Event dependency graph contains a cycle")]
    EventGraphCycle,
    #[error("T4: mkt.event_family has no mkt.event_signal producer")]
    EventWithoutSignaler,
    #[error("T4: mkt.event_signal cannot divide symbolic grid bound by non-unit divisor {divisor}")]
    SymbolicNonUnitTrigger { divisor: u64 },
    #[error("T4: unreferenced symbolic grid dimension cannot collapse into a static Event trigger")]
    SymbolicUnreferencedGridDim,
    #[error(
        "T4: mkt.event_family triggers {declared:?} do not match static producer count {computed:?}"
    )]
    EventTriggerMismatch {
        declared: Vec<DimTrigger>,
        computed: Vec<DimTrigger>,
    },
    #[error("T4: mkt.event_signal precedes HBM store (or store wait) in the same task/role")]
    SignalBeforeStoreComplete,
    #[error("T4: HBM load from gated buffer precedes mkt.event_wait")]
    LoadBeforeEventWait,
    #[error("T4: task reads intermediate HBM buffer without waiting on its producer Event")]
    MissingEventWaitForBuffer,
}

fn op_id_string(ctx: &Context, op: Ptr<Operation>) -> String {
    Operation::get_op_dyn(op, ctx).get_opid().to_string()
}

// =======================================================================
// Public entry points
// =======================================================================

/// Returns `true` if `task` is in Stage B (warp-specialized, containing at
/// least one `mkt.channel` or `mkt.role`), `false` if in Stage A.
pub fn is_task_warp_specialized(ctx: &Context, task: TaskFamilyOp) -> bool {
    let body = task.get_body_block(ctx);
    body.deref(ctx)
        .iter(ctx)
        .any(|op| Operation::is_op::<ChannelOp>(op, ctx) || Operation::is_op::<RoleOp>(op, ctx))
}

/// Verifies an [`MktGraphOp`] (both Stage A and Stage B) against op-local
/// invariants and target-neutral static safety/progress rules `T1–T5`.
pub fn verify_mkt_graph(ctx: &Context, graph: MktGraphOp) -> Result<()> {
    // Step 0: Run all built-in op/type/attribute verifiers (covers T5 + isolation).
    graph.get_operation().deref(ctx).verify(ctx)?;

    let entry = graph.get_entry_block(ctx);
    let mut events: HashMap<Value, EventFamilyOp> = HashMap::new();
    let mut alloc_gbufs: HashSet<Value> = HashSet::new();
    let mut tasks: Vec<TaskFamilyOp> = Vec::new();

    for op in entry.deref(ctx).iter(ctx) {
        if let Some(alloc) = Operation::get_op::<AllocaOp>(op, ctx) {
            alloc_gbufs.insert(alloc.get_result_buf(ctx));
        } else if let Some(ev) = Operation::get_op::<EventFamilyOp>(op, ctx) {
            events.insert(ev.get_result_event(ctx), ev);
        } else if let Some(task) = Operation::get_op::<TaskFamilyOp>(op, ctx) {
            tasks.push(task);
        } else {
            let op_name = op_id_string(ctx, op);
            return verify_err!(
                op.deref(ctx).loc().clone(),
                MktVerifyErr::UnexpectedGraphOp { op_name }
            );
        }
    }

    // Step 1: Per-task T1, T2, T3 checks + collect T4 cross-SM metadata.
    let mut t4 = T4Collector::new(events, alloc_gbufs, tasks.len());

    for (task_idx, &task) in tasks.iter().enumerate() {
        verify_task(ctx, task, task_idx, &mut t4)?;
    }

    // Step 2: Cross-SM T4 verification (acyclicity, trigger counts, RAW ordering).
    t4.verify(ctx)?;

    Ok(())
}

// =======================================================================
// Per-Task Verification (T1, T2, T3) + T4 Info Collection
// =======================================================================

#[derive(Clone, Debug)]
enum CoordSource {
    Grid { dim: usize, bound: BoundExpr },
    Loop { bound: BoundExpr },
}

fn verify_task(
    ctx: &Context,
    task: TaskFamilyOp,
    task_idx: usize,
    t4: &mut T4Collector,
) -> Result<()> {
    let body = task.get_body_block(ctx);
    let grid = task
        .get_attr_grid(ctx)
        .expect("verified TaskFamilyOp has grid")
        .bounds()
        .to_vec();
    let grid_len = grid.len();

    // Map task body block args to graph-level values (events/gbufs) and grid coords.
    let mut task_to_graph: HashMap<Value, Value> = HashMap::new();
    let mut task_coords: HashMap<Value, CoordSource> = HashMap::new();
    {
        let op_ref = task.get_operation().deref(ctx);
        let b = body.deref(ctx);
        for (d, bound) in grid.iter().enumerate() {
            task_coords.insert(
                b.get_argument(d),
                CoordSource::Grid {
                    dim: d,
                    bound: bound.clone(),
                },
            );
        }
        for i in 0..op_ref.get_num_operands() {
            let outer_val = op_ref.get_operand(i);
            let inner_arg = b.get_argument(grid_len + i);
            task_to_graph.insert(inner_arg, outer_val);
        }
    }

    let specialized = is_task_warp_specialized(ctx, task);
    if specialized {
        verify_stage_b_task(ctx, task, task_idx, &grid, &task_to_graph, &task_coords, t4)
    } else {
        verify_stage_a_task(ctx, task, task_idx, &grid, &task_to_graph, &task_coords, t4)
    }
}

// -----------------------------------------------------------------------
// Stage A Task Verification
// -----------------------------------------------------------------------

fn verify_stage_a_task(
    ctx: &Context,
    task: TaskFamilyOp,
    task_idx: usize,
    grid: &[BoundExpr],
    val_to_graph: &HashMap<Value, Value>,
    coords: &HashMap<Value, CoordSource>,
    t4: &mut T4Collector,
) -> Result<()> {
    let body = task.get_body_block(ctx);
    let mut scope_coords = coords.clone();
    let mut state = StageAOrderState::default();
    walk_stage_a_block(
        ctx,
        body,
        task_idx,
        grid,
        &[],
        val_to_graph,
        &mut scope_coords,
        &mut state,
        t4,
    )?;
    t4.record_task_order_info(task_idx, state.order);
    Ok(())
}

#[derive(Default)]
struct StageAOrderState {
    order: TaskOrderSummary,
    seen_signal: bool,
    waited_events_in_scope: HashSet<Value>,
}

#[allow(clippy::too_many_arguments)]
fn walk_stage_a_block(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    task_idx: usize,
    grid: &[BoundExpr],
    loop_bounds: &[BoundExpr],
    val_to_graph: &HashMap<Value, Value>,
    coords: &mut HashMap<Value, CoordSource>,
    state: &mut StageAOrderState,
    t4: &mut T4Collector,
) -> Result<()> {
    let saved_waited = state.waited_events_in_scope.clone();
    let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
    for op in ops {
        let loc = op.deref(ctx).loc().clone();
        if Operation::is_op::<YieldOp>(op, ctx)
            || Operation::is_op::<TileZeroOp>(op, ctx)
            || Operation::is_op::<MmaOp>(op, ctx)
            || Operation::is_op::<TileCastOp>(op, ctx)
            || Operation::is_op::<TileReluOp>(op, ctx)
        {
            continue;
        }
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            let bound = for_op
                .get_attr_bound(ctx)
                .expect("verified ForOp has bound")
                .bound()
                .clone();
            let step = for_op.step_coord(ctx);
            coords.insert(
                step,
                CoordSource::Loop {
                    bound: bound.clone(),
                },
            );
            let mut next_loops = loop_bounds.to_vec();
            next_loops.push(bound);
            walk_stage_a_block(
                ctx,
                for_op.get_body_block(ctx),
                task_idx,
                grid,
                &next_loops,
                val_to_graph,
                coords,
                state,
                t4,
            )?;
            continue;
        }
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            if let Some(&ev_graph) = val_to_graph.get(&wait.event(ctx)) {
                t4.record_wait(task_idx, ev_graph);
                state.waited_events_in_scope.insert(ev_graph);
            }
            continue;
        }
        if let Some(sig) = Operation::get_op::<EventSignalOp>(op, ctx) {
            state.seen_signal = true;
            if let Some(&ev_graph) = val_to_graph.get(&sig.event(ctx)) {
                t4.record_signal(ctx, task_idx, ev_graph, sig, grid, loop_bounds, coords, loc)?;
            }
            continue;
        }
        if let Some(load) = Operation::get_op::<LoadTileOp>(op, ctx) {
            if let Some(&gbuf_graph) = val_to_graph.get(&load.gbuf(ctx)) {
                state.order.loads.push(LoadRecord {
                    gbuf: gbuf_graph,
                    waited_events: state.waited_events_in_scope.clone(),
                    loc,
                });
            }
            continue;
        }
        if let Some(store) = Operation::get_op::<StoreTileOp>(op, ctx) {
            if state.seen_signal {
                return verify_err!(loc, MktVerifyErr::SignalBeforeStoreComplete);
            }
            if let Some(&gbuf_graph) = val_to_graph.get(&store.gbuf(ctx)) {
                t4.record_buffer_write(task_idx, gbuf_graph);
            }
            continue;
        }
        let op_name = op_id_string(ctx, op);
        return verify_err!(loc, MktVerifyErr::UnexpectedStageAOp { op_name });
    }
    state.waited_events_in_scope = saved_waited;
    Ok(())
}

// -----------------------------------------------------------------------
// Stage B Task Verification (T1, T2, T3 + T4 collection)
// -----------------------------------------------------------------------

struct ChannelInfo {
    op: Ptr<Operation>,
    tx: Value,
    rx: Value,
}

fn verify_stage_b_task(
    ctx: &Context,
    task: TaskFamilyOp,
    task_idx: usize,
    grid: &[BoundExpr],
    task_to_graph: &HashMap<Value, Value>,
    task_coords: &HashMap<Value, CoordSource>,
    t4: &mut T4Collector,
) -> Result<()> {
    let body = task.get_body_block(ctx);
    let mut channels: Vec<ChannelInfo> = Vec::new();
    let mut roles: Vec<RoleOp> = Vec::new();

    for op in body.deref(ctx).iter(ctx) {
        if Operation::is_op::<YieldOp>(op, ctx) {
            continue;
        }
        if let Some(ch) = Operation::get_op::<ChannelOp>(op, ctx) {
            let tx = ch.get_result_tx(ctx);
            let rx = ch.get_result_rx(ctx);
            channels.push(ChannelInfo { op, tx, rx });
        } else if let Some(role) = Operation::get_op::<RoleOp>(op, ctx) {
            roles.push(role);
        } else {
            return verify_err!(
                op.deref(ctx).loc().clone(),
                MktVerifyErr::MixedTaskSpecialization
            );
        }
    }

    // T1: Every channel's tx is passed to exactly 1 role, rx to 1 different role.
    let mut tx_owner: HashMap<Value, Vec<(usize, Value)>> = HashMap::new();
    let mut rx_owner: HashMap<Value, Vec<(usize, Value)>> = HashMap::new();

    for (role_idx, &role) in roles.iter().enumerate() {
        let role_op = role.get_operation();
        let entry = role.get_entry_block(ctx);
        let num_opds = role_op.deref(ctx).get_num_operands();
        for i in 0..num_opds {
            let outer_val = role_op.deref(ctx).get_operand(i);
            let inner_arg = entry.deref(ctx).get_argument(i);
            if ChannelTxType::of_value(ctx, outer_val).is_ok() {
                tx_owner
                    .entry(outer_val)
                    .or_default()
                    .push((role_idx, inner_arg));
            } else if ChannelRxType::of_value(ctx, outer_val).is_ok() {
                rx_owner
                    .entry(outer_val)
                    .or_default()
                    .push((role_idx, inner_arg));
            }
        }
    }

    struct ChannelBinding {
        op: Ptr<Operation>,
        prod_role: usize,
        tx_arg: Value,
        cons_role: usize,
        rx_arg: Value,
    }
    let mut bindings = Vec::with_capacity(channels.len());
    for ch in &channels {
        let tx_total_uses = ch.tx.num_uses(ctx);
        let tx_roles = tx_owner.get(&ch.tx).map(Vec::as_slice).unwrap_or(&[]);
        if tx_total_uses != 1 || tx_roles.len() != 1 {
            return verify_err!(
                ch.op.deref(ctx).loc().clone(),
                MktVerifyErr::ChannelEndpointNotExclusive {
                    endpoint: "tx",
                    uses: tx_total_uses,
                }
            );
        }
        let rx_total_uses = ch.rx.num_uses(ctx);
        let rx_roles = rx_owner.get(&ch.rx).map(Vec::as_slice).unwrap_or(&[]);
        if rx_total_uses != 1 || rx_roles.len() != 1 {
            return verify_err!(
                ch.op.deref(ctx).loc().clone(),
                MktVerifyErr::ChannelEndpointNotExclusive {
                    endpoint: "rx",
                    uses: rx_total_uses,
                }
            );
        }
        let (prod_role, tx_arg) = tx_roles[0];
        let (cons_role, rx_arg) = rx_roles[0];
        if prod_role == cons_role {
            return verify_err!(
                ch.op.deref(ctx).loc().clone(),
                MktVerifyErr::ChannelSelfLoop
            );
        }
        bindings.push(ChannelBinding {
            op: ch.op,
            prod_role,
            tx_arg,
            cons_role,
            rx_arg,
        });
    }

    // Per-role T2 (linearity + lifecycle), T3 (rates + peak live), and T4 collection.
    let mut role_rates: Vec<RoleChannelRates> = Vec::with_capacity(roles.len());
    let mut task_order = TaskOrderSummary::default();

    for &role in &roles {
        let mut role_to_graph: HashMap<Value, Value> = HashMap::new();
        let mut role_coords: HashMap<Value, CoordSource> = HashMap::new();
        let mut tx_depths: HashMap<Value, u32> = HashMap::new();
        let mut rx_depths: HashMap<Value, u32> = HashMap::new();

        {
            let role_op = role.get_operation().deref(ctx);
            let entry = role.get_entry_block(ctx).deref(ctx);
            for i in 0..role_op.get_num_operands() {
                let outer_val = role_op.get_operand(i);
                let inner_arg = entry.get_argument(i);
                if let Some(&g_val) = task_to_graph.get(&outer_val) {
                    role_to_graph.insert(inner_arg, g_val);
                }
                if let Some(cs) = task_coords.get(&outer_val) {
                    role_coords.insert(inner_arg, cs.clone());
                }
                if let Ok(tx_ty) = ChannelTxType::of_value(ctx, inner_arg) {
                    tx_depths.insert(inner_arg, tx_ty.depth());
                } else if let Ok(rx_ty) = ChannelRxType::of_value(ctx, inner_arg) {
                    rx_depths.insert(inner_arg, rx_ty.depth());
                }
            }
        }

        let mut st = RoleVerifyState {
            tx_depths,
            rx_depths,
            ..Default::default()
        };

        walk_stage_b_block(
            ctx,
            role.get_entry_block(ctx),
            task_idx,
            grid,
            &[],
            &role_to_graph,
            &mut role_coords,
            &mut st,
            t4,
        )?;

        task_order.loads.extend(st.loads);
        role_rates.push(st.rates);
    }

    t4.record_task_order_info(task_idx, task_order);

    // T3: Check static SDF push rate == pop rate for every channel.
    for b in &bindings {
        let push_rate = role_rates[b.prod_role]
            .pushes
            .get(&b.tx_arg)
            .cloned()
            .unwrap_or_default();
        let pop_rate = role_rates[b.cons_role]
            .pops
            .get(&b.rx_arg)
            .cloned()
            .unwrap_or_default();
        if push_rate != pop_rate {
            return verify_err!(
                b.op.deref(ctx).loc().clone(),
                MktVerifyErr::ChannelRateMismatch
            );
        }
    }

    Ok(())
}

/// Canonical symbolic rate expression: sum of `(sorted symbolic BoundExpr factors) -> static coeff`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct RateExpr {
    terms: BTreeMap<Vec<(String, i64)>, u128>,
}

impl RateExpr {
    fn add_enclosing(&mut self, enclosing: &[BoundExpr]) {
        let mut coeff: u128 = 1;
        let mut syms: Vec<(String, i64)> = Vec::new();
        for b in enclosing {
            match b {
                BoundExpr::Static(n) => coeff *= *n as u128,
                BoundExpr::CdivSym { sym, tile } => syms.push((sym.to_string(), *tile)),
            }
        }
        syms.sort();
        *self.terms.entry(syms).or_insert(0) += coeff;
    }
}

#[derive(Default)]
struct RoleChannelRates {
    pushes: HashMap<Value, RateExpr>,
    pops: HashMap<Value, RateExpr>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageOrigin {
    Acquired(Value),
    Popped(Value),
}

#[derive(Default)]
struct RoleVerifyState {
    tx_depths: HashMap<Value, u32>,
    rx_depths: HashMap<Value, u32>,
    live_tx: HashMap<Value, u32>,
    live_rx: HashMap<Value, u32>,
    page_origin: HashMap<Value, PageOrigin>,
    pending_store_tokens: HashSet<Value>,
    seen_signal: bool,
    waited_events_in_scope: HashSet<Value>,
    rates: RoleChannelRates,
    loads: Vec<LoadRecord>,
}

#[allow(clippy::too_many_arguments)]
fn walk_stage_b_block(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    task_idx: usize,
    grid: &[BoundExpr],
    loop_bounds: &[BoundExpr],
    val_to_graph: &HashMap<Value, Value>,
    coords: &mut HashMap<Value, CoordSource>,
    st: &mut RoleVerifyState,
    t4: &mut T4Collector,
) -> Result<()> {
    let saved_waited = st.waited_events_in_scope.clone();
    let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();

    for op in ops {
        let loc = op.deref(ctx).loc().clone();
        let op_name = op_id_string(ctx, op);

        // T2: Check exact linearity (num_uses == 1) for every linear result of this op.
        {
            let op_ref = op.deref(ctx);
            for r_idx in 0..op_ref.get_num_results() {
                let res = op_ref.get_result(r_idx);
                let ty = res.get_type(ctx);
                if is_linear_type(ctx, ty) {
                    let kind = if ty.deref(ctx).is::<PageType>() {
                        "mkt.page"
                    } else {
                        "mkt.token"
                    };
                    let uses = res.num_uses(ctx);
                    if uses == 0 {
                        return verify_err!(
                            loc,
                            MktVerifyErr::LeakedLinearValue {
                                op_name: op_name.clone(),
                                kind,
                            }
                        );
                    }
                    if uses > 1 {
                        return verify_err!(
                            loc,
                            MktVerifyErr::DoubleUsedLinearValue {
                                op_name: op_name.clone(),
                                kind,
                                uses,
                            }
                        );
                    }
                }
            }
        }

        // Dispatch by Stage-B op kind.
        if Operation::is_op::<RoleEndOp>(op, ctx)
            || Operation::is_op::<YieldOp>(op, ctx)
            || Operation::is_op::<TileZeroOp>(op, ctx)
            || Operation::is_op::<TileCastOp>(op, ctx)
            || Operation::is_op::<TileReluOp>(op, ctx)
        {
            check_no_token_operands(ctx, op, loc)?;
            continue;
        }

        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            check_no_token_operands(ctx, op, loc)?;
            let bound = for_op
                .get_attr_bound(ctx)
                .expect("verified ForOp has bound")
                .bound()
                .clone();
            let step = for_op.step_coord(ctx);
            coords.insert(
                step,
                CoordSource::Loop {
                    bound: bound.clone(),
                },
            );
            let mut next_loops = loop_bounds.to_vec();
            next_loops.push(bound);
            walk_stage_b_block(
                ctx,
                for_op.get_body_block(ctx),
                task_idx,
                grid,
                &next_loops,
                val_to_graph,
                coords,
                st,
                t4,
            )?;
            continue;
        }

        if let Some(acq) = Operation::get_op::<ChAcquireOp>(op, ctx) {
            let tx = acq.get_operand_tx(ctx);
            let page = acq.get_result_page(ctx);
            let live = st.live_tx.entry(tx).or_insert(0);
            *live += 1;
            let depth = st.tx_depths.get(&tx).copied().unwrap_or(0);
            if *live > depth {
                return verify_err!(
                    loc,
                    MktVerifyErr::ChannelCapacityExceeded { live: *live, depth }
                );
            }
            st.page_origin.insert(page, PageOrigin::Acquired(tx));
            continue;
        }

        if let Some(push) = Operation::get_op::<ChPushOp>(op, ctx) {
            let tx = push.get_operand_tx(ctx);
            let page = push.get_operand_page(ctx);
            match st.page_origin.get(&page).copied() {
                Some(PageOrigin::Acquired(orig_tx)) if orig_tx == tx => {}
                Some(PageOrigin::Acquired(_)) => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::PageChannelMismatch {
                            op_name: "mkt.ch_push"
                        }
                    );
                }
                _ => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::InvalidPageLifecycle {
                            op_name: "mkt.ch_push",
                            detail: "page was not acquired from a tx channel",
                        }
                    );
                }
            }
            if let Some(live) = st.live_tx.get_mut(&tx) {
                *live = live.saturating_sub(1);
            }
            st.rates
                .pushes
                .entry(tx)
                .or_default()
                .add_enclosing(loop_bounds);
            continue;
        }

        if let Some(push) = Operation::get_op::<ChPushAsyncOp>(op, ctx) {
            let tx = push.get_operand_tx(ctx);
            let page = push.get_operand_page(ctx);
            match st.page_origin.get(&page).copied() {
                Some(PageOrigin::Acquired(orig_tx)) if orig_tx == tx => {}
                Some(PageOrigin::Acquired(_)) => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::PageChannelMismatch {
                            op_name: "mkt.ch_push_async"
                        }
                    );
                }
                _ => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::InvalidPageLifecycle {
                            op_name: "mkt.ch_push_async",
                            detail: "page was not acquired from a tx channel",
                        }
                    );
                }
            }
            if let Some(live) = st.live_tx.get_mut(&tx) {
                *live = live.saturating_sub(1);
            }
            st.rates
                .pushes
                .entry(tx)
                .or_default()
                .add_enclosing(loop_bounds);
            continue;
        }

        if let Some(pop) = Operation::get_op::<ChPopOp>(op, ctx) {
            let rx = pop.get_operand_rx(ctx);
            let page = pop.get_result_page(ctx);
            let live = st.live_rx.entry(rx).or_insert(0);
            *live += 1;
            let depth = st.rx_depths.get(&rx).copied().unwrap_or(0);
            if *live > depth {
                return verify_err!(
                    loc,
                    MktVerifyErr::ChannelCapacityExceeded { live: *live, depth }
                );
            }
            st.page_origin.insert(page, PageOrigin::Popped(rx));
            st.rates
                .pops
                .entry(rx)
                .or_default()
                .add_enclosing(loop_bounds);
            continue;
        }

        if let Some(rel) = Operation::get_op::<ChReleaseOp>(op, ctx) {
            let rx = rel.get_operand_rx(ctx);
            let page = rel.get_operand_page(ctx);
            match st.page_origin.get(&page).copied() {
                Some(PageOrigin::Popped(orig_rx)) if orig_rx == rx => {}
                Some(PageOrigin::Popped(_)) => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::PageChannelMismatch {
                            op_name: "mkt.ch_release"
                        }
                    );
                }
                _ => {
                    return verify_err!(
                        loc,
                        MktVerifyErr::InvalidPageLifecycle {
                            op_name: "mkt.ch_release",
                            detail: "page was not popped from an rx channel",
                        }
                    );
                }
            }
            if let Some(live) = st.live_rx.get_mut(&rx) {
                *live = live.saturating_sub(1);
            }
            continue;
        }

        if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
            let in_page = load.page(ctx);
            let Some(origin @ PageOrigin::Acquired(_)) = st.page_origin.get(&in_page).copied()
            else {
                return verify_err!(
                    loc,
                    MktVerifyErr::InvalidPageLifecycle {
                        op_name: "mkt.load_async",
                        detail: "load_async requires an acquired tx page",
                    }
                );
            };
            st.page_origin.insert(load.get_result_page(ctx), origin);
            if let Some(&gbuf_graph) = val_to_graph.get(&load.gbuf(ctx)) {
                st.loads.push(LoadRecord {
                    gbuf: gbuf_graph,
                    waited_events: st.waited_events_in_scope.clone(),
                    loc,
                });
            }
            continue;
        }

        if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
            if st.seen_signal {
                return verify_err!(loc, MktVerifyErr::SignalBeforeStoreComplete);
            }
            let in_page = store.page(ctx);
            let Some(origin @ PageOrigin::Popped(_)) = st.page_origin.get(&in_page).copied() else {
                return verify_err!(
                    loc,
                    MktVerifyErr::InvalidPageLifecycle {
                        op_name: "mkt.store_async",
                        detail: "store_async requires a popped rx page",
                    }
                );
            };
            st.page_origin.insert(store.get_result_page(ctx), origin);
            st.pending_store_tokens.insert(store.get_result_token(ctx));
            if let Some(&gbuf_graph) = val_to_graph.get(&store.gbuf(ctx)) {
                t4.record_buffer_write(task_idx, gbuf_graph);
            }
            continue;
        }

        if let Some(wp) = Operation::get_op::<WritePageOp>(op, ctx) {
            let in_page = wp.get_operand_page(ctx);
            let Some(origin @ PageOrigin::Acquired(_)) = st.page_origin.get(&in_page).copied()
            else {
                return verify_err!(
                    loc,
                    MktVerifyErr::InvalidPageLifecycle {
                        op_name: "mkt.write_page",
                        detail: "write_page requires an acquired tx page",
                    }
                );
            };
            st.page_origin.insert(wp.get_result_out_page(ctx), origin);
            continue;
        }

        if let Some(mma) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
            let lhs = mma.get_operand_lhs(ctx);
            let rhs = mma.get_operand_rhs(ctx);
            let Some(lo @ PageOrigin::Popped(_)) = st.page_origin.get(&lhs).copied() else {
                return verify_err!(
                    loc,
                    MktVerifyErr::InvalidPageLifecycle {
                        op_name: "mkt.mma_async",
                        detail: "mma_async lhs requires a popped rx page",
                    }
                );
            };
            let Some(ro @ PageOrigin::Popped(_)) = st.page_origin.get(&rhs).copied() else {
                return verify_err!(
                    loc,
                    MktVerifyErr::InvalidPageLifecycle {
                        op_name: "mkt.mma_async",
                        detail: "mma_async rhs requires a popped rx page",
                    }
                );
            };
            st.page_origin.insert(mma.get_result_out_lhs(ctx), lo);
            st.page_origin.insert(mma.get_result_out_rhs(ctx), ro);
            continue;
        }

        if let Some(wait) = Operation::get_op::<WaitOp>(op, ctx) {
            let tok = wait.token(ctx);
            st.pending_store_tokens.remove(&tok);
            let op_ref = op.deref(ctx);
            for i in 0..op_ref.get_num_results() {
                let carried_in = op_ref.get_operand(1 + i);
                let carried_out = op_ref.get_result(i);
                if let Some(&origin) = st.page_origin.get(&carried_in) {
                    st.page_origin.insert(carried_out, origin);
                }
            }
            continue;
        }

        if let Some(ev_wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            if let Some(&ev_graph) = val_to_graph.get(&ev_wait.event(ctx)) {
                t4.record_wait(task_idx, ev_graph);
                st.waited_events_in_scope.insert(ev_graph);
            }
            continue;
        }

        if let Some(ev_sig) = Operation::get_op::<EventSignalOp>(op, ctx) {
            if !st.pending_store_tokens.is_empty() {
                return verify_err!(loc, MktVerifyErr::SignalBeforeStoreComplete);
            }
            st.seen_signal = true;
            if let Some(&ev_graph) = val_to_graph.get(&ev_sig.event(ctx)) {
                t4.record_signal(
                    ctx,
                    task_idx,
                    ev_graph,
                    ev_sig,
                    grid,
                    loop_bounds,
                    coords,
                    loc,
                )?;
            }
            continue;
        }

        return verify_err!(loc, MktVerifyErr::UnexpectedStageBOp { op_name });
    }

    st.waited_events_in_scope = saved_waited;
    Ok(())
}

fn check_no_token_operands(ctx: &Context, op: Ptr<Operation>, loc: Location) -> Result<()> {
    let op_ref = op.deref(ctx);
    for i in 0..op_ref.get_num_operands() {
        if op_ref
            .get_operand(i)
            .get_type(ctx)
            .deref(ctx)
            .is::<TokenType>()
        {
            return verify_err!(loc, MktVerifyErr::InvalidTokenConsumer);
        }
    }
    Ok(())
}

// =======================================================================
// T4: Cross-SM Event DAG, Static Trigger Counts, & Buffer-Event Ordering
// =======================================================================

struct LoadRecord {
    gbuf: Value,
    waited_events: HashSet<Value>,
    loc: Location,
}

#[derive(Default)]
struct TaskOrderSummary {
    loads: Vec<LoadRecord>,
}

struct SignalSummary {
    task_idx: usize,
    div_triggers: Vec<Option<DimTrigger>>,
    unreferenced_prod: u64,
    loc: Location,
}

struct T4Collector {
    events: HashMap<Value, EventFamilyOp>,
    alloc_gbufs: HashSet<Value>,
    num_tasks: usize,
    signals_by_event: HashMap<Value, Vec<SignalSummary>>,
    waiters_by_event: HashMap<Value, HashSet<usize>>,
    writers_by_gbuf: HashMap<Value, HashSet<usize>>,
    events_by_task_signaler: HashMap<usize, HashSet<Value>>,
    task_orders: Vec<TaskOrderSummary>,
}

impl T4Collector {
    fn new(
        events: HashMap<Value, EventFamilyOp>,
        alloc_gbufs: HashSet<Value>,
        num_tasks: usize,
    ) -> Self {
        Self {
            events,
            alloc_gbufs,
            num_tasks,
            signals_by_event: HashMap::new(),
            waiters_by_event: HashMap::new(),
            writers_by_gbuf: HashMap::new(),
            events_by_task_signaler: HashMap::new(),
            task_orders: (0..num_tasks)
                .map(|_| TaskOrderSummary::default())
                .collect(),
        }
    }

    fn record_wait(&mut self, task_idx: usize, ev_graph: Value) {
        self.waiters_by_event
            .entry(ev_graph)
            .or_default()
            .insert(task_idx);
    }

    fn record_buffer_write(&mut self, task_idx: usize, gbuf_graph: Value) {
        self.writers_by_gbuf
            .entry(gbuf_graph)
            .or_default()
            .insert(task_idx);
    }

    fn record_task_order_info(&mut self, task_idx: usize, order: TaskOrderSummary) {
        self.task_orders[task_idx] = order;
    }

    #[allow(clippy::too_many_arguments)]
    fn record_signal(
        &mut self,
        ctx: &Context,
        task_idx: usize,
        ev_graph: Value,
        sig: EventSignalOp,
        grid: &[BoundExpr],
        loop_bounds: &[BoundExpr],
        coords: &HashMap<Value, CoordSource>,
        loc: Location,
    ) -> Result<()> {
        self.events_by_task_signaler
            .entry(task_idx)
            .or_default()
            .insert(ev_graph);

        let coord_attr = sig
            .get_attr_coord(ctx)
            .expect("verified EventSignalOp has coord");
        let coord_opds = sig.coord_operands(ctx);

        let mut referenced_grid_dims: HashSet<usize> = HashSet::new();
        let mut div_triggers: Vec<Option<DimTrigger>> =
            Vec::with_capacity(coord_attr.entries().len());

        for &entry in coord_attr.entries() {
            match entry {
                EventCoordEntry::Zero => div_triggers.push(None),
                EventCoordEntry::Div { arg_idx, divisor } => {
                    let c_val = coord_opds[arg_idx];
                    let bound = match coords.get(&c_val) {
                        Some(CoordSource::Grid { dim, bound }) => {
                            referenced_grid_dims.insert(*dim);
                            bound.clone()
                        }
                        Some(CoordSource::Loop { bound }) => bound.clone(),
                        None => BoundExpr::Static(1),
                    };
                    let trig = compute_dim_trigger(&bound, divisor as u64, loc.clone())?;
                    div_triggers.push(Some(trig));
                }
            }
        }

        let mut unreferenced_prod: u64 = 1;
        for (d, bound) in grid.iter().enumerate() {
            if !referenced_grid_dims.contains(&d) {
                match bound {
                    BoundExpr::Static(n) => unreferenced_prod *= *n as u64,
                    BoundExpr::CdivSym { .. } => {
                        return verify_err!(loc, MktVerifyErr::SymbolicUnreferencedGridDim);
                    }
                }
            }
        }
        for bound in loop_bounds {
            match bound {
                BoundExpr::Static(n) => unreferenced_prod *= *n as u64,
                BoundExpr::CdivSym { .. } => {
                    return verify_err!(loc, MktVerifyErr::SymbolicUnreferencedGridDim);
                }
            }
        }

        self.signals_by_event
            .entry(ev_graph)
            .or_default()
            .push(SignalSummary {
                task_idx,
                div_triggers,
                unreferenced_prod,
                loc,
            });
        Ok(())
    }

    fn verify(&self, ctx: &Context) -> Result<()> {
        self.verify_dag_acyclic(ctx)?;
        self.verify_trigger_counts(ctx)?;
        self.verify_wait_before_load()?;
        Ok(())
    }

    fn verify_dag_acyclic(&self, ctx: &Context) -> Result<()> {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.num_tasks];
        let mut indeg: Vec<usize> = vec![0; self.num_tasks];
        let mut any_loc = Location::Unknown;

        for (ev_val, ev_op) in &self.events {
            any_loc = ev_op.loc(ctx);
            let Some(sigs) = self.signals_by_event.get(ev_val) else {
                continue;
            };
            let Some(waiters) = self.waiters_by_event.get(ev_val) else {
                continue;
            };
            for s in sigs {
                for &w in waiters {
                    if s.task_idx == w {
                        return verify_err!(s.loc.clone(), MktVerifyErr::EventGraphCycle);
                    }
                    adj[s.task_idx].push(w);
                    indeg[w] += 1;
                }
            }
        }

        let mut q: VecDeque<usize> = indeg
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d == 0).then_some(i))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = q.pop_front() {
            visited += 1;
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push_back(v);
                }
            }
        }
        if visited != self.num_tasks {
            return verify_err!(any_loc, MktVerifyErr::EventGraphCycle);
        }
        Ok(())
    }

    fn verify_trigger_counts(&self, ctx: &Context) -> Result<()> {
        for (ev_val, ev_op) in &self.events {
            let declared = ev_op
                .get_attr_triggers(ctx)
                .expect("verified EventFamilyOp has triggers")
                .triggers()
                .to_vec();
            let Some(sigs) = self.signals_by_event.get(ev_val) else {
                return verify_err!(ev_op.loc(ctx), MktVerifyErr::EventWithoutSignaler);
            };
            if sigs.is_empty() {
                return verify_err!(ev_op.loc(ctx), MktVerifyErr::EventWithoutSignaler);
            }

            if sigs.len() == 1 {
                let s = &sigs[0];
                let computed = resolve_single_signaler_triggers(s, &declared, ev_op.loc(ctx))?;
                if computed != declared {
                    return verify_err!(
                        ev_op.loc(ctx),
                        MktVerifyErr::EventTriggerMismatch { declared, computed }
                    );
                }
            } else {
                let mut total_computed: u64 = 0;
                for s in sigs {
                    let mut p = s.unreferenced_prod;
                    for dt in &s.div_triggers {
                        match dt {
                            None => {}
                            Some(DimTrigger::Uniform(c)) => p *= *c,
                            Some(DimTrigger::WithTail { .. }) => {
                                return verify_err!(
                                    ev_op.loc(ctx),
                                    MktVerifyErr::EventTriggerMismatch {
                                        declared,
                                        computed: vec![],
                                    }
                                );
                            }
                        }
                    }
                    total_computed += p;
                }
                let mut total_declared: u64 = 1;
                for d in &declared {
                    match d {
                        DimTrigger::Uniform(c) => total_declared *= *c,
                        DimTrigger::WithTail { .. } => {
                            return verify_err!(
                                ev_op.loc(ctx),
                                MktVerifyErr::EventTriggerMismatch {
                                    declared,
                                    computed: vec![DimTrigger::Uniform(total_computed)],
                                }
                            );
                        }
                    }
                }
                if total_computed != total_declared {
                    return verify_err!(
                        ev_op.loc(ctx),
                        MktVerifyErr::EventTriggerMismatch {
                            declared,
                            computed: vec![DimTrigger::Uniform(total_computed)],
                        }
                    );
                }
            }
        }
        Ok(())
    }

    fn verify_wait_before_load(&self) -> Result<()> {
        for (task_idx, order) in self.task_orders.iter().enumerate() {
            for load in &order.loads {
                if !self.alloc_gbufs.contains(&load.gbuf) {
                    continue;
                }
                let Some(writers) = self.writers_by_gbuf.get(&load.gbuf) else {
                    continue;
                };
                for &writer_task in writers {
                    if writer_task == task_idx {
                        continue;
                    }
                    let writer_events = self
                        .events_by_task_signaler
                        .get(&writer_task)
                        .cloned()
                        .unwrap_or_default();
                    let waited_before_load = writer_events
                        .iter()
                        .any(|ev| load.waited_events.contains(ev));
                    if !waited_before_load {
                        let task_waits_somewhere = writer_events.iter().any(|ev| {
                            self.waiters_by_event
                                .get(ev)
                                .is_some_and(|ws| ws.contains(&task_idx))
                        });
                        if task_waits_somewhere {
                            return verify_err!(
                                load.loc.clone(),
                                MktVerifyErr::LoadBeforeEventWait
                            );
                        } else {
                            return verify_err!(
                                load.loc.clone(),
                                MktVerifyErr::MissingEventWaitForBuffer
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn compute_dim_trigger(bound: &BoundExpr, divisor: u64, loc: Location) -> Result<DimTrigger> {
    if divisor == 1 {
        return Ok(DimTrigger::Uniform(1));
    }
    match bound {
        BoundExpr::Static(n) => {
            let n = *n as u64;
            let rem = n % divisor;
            if rem == 0 {
                Ok(DimTrigger::Uniform(divisor))
            } else if n < divisor {
                Ok(DimTrigger::Uniform(n))
            } else {
                Ok(DimTrigger::WithTail {
                    interior: divisor,
                    tail: rem,
                })
            }
        }
        BoundExpr::CdivSym { .. } => {
            verify_err!(loc, MktVerifyErr::SymbolicNonUnitTrigger { divisor })
        }
    }
}

fn resolve_single_signaler_triggers(
    s: &SignalSummary,
    declared: &[DimTrigger],
    loc: Location,
) -> Result<Vec<DimTrigger>> {
    let zero_indices: Vec<usize> = s
        .div_triggers
        .iter()
        .enumerate()
        .filter_map(|(i, dt)| dt.is_none().then_some(i))
        .collect();

    let mut computed: Vec<DimTrigger> = Vec::with_capacity(s.div_triggers.len());
    match zero_indices.len() {
        0 => {
            if s.unreferenced_prod != 1 {
                return verify_err!(
                    loc,
                    MktVerifyErr::EventTriggerMismatch {
                        declared: declared.to_vec(),
                        computed: s.div_triggers.iter().filter_map(|d| *d).collect(),
                    }
                );
            }
            for dt in &s.div_triggers {
                computed.push(dt.expect("no None entries"));
            }
        }
        1 => {
            for dt in &s.div_triggers {
                match dt {
                    Some(t) => computed.push(*t),
                    None => computed.push(DimTrigger::Uniform(s.unreferenced_prod)),
                }
            }
        }
        _ => {
            let mut zero_declared_prod: u64 = 1;
            for &zi in &zero_indices {
                match declared.get(zi) {
                    Some(DimTrigger::Uniform(c)) => zero_declared_prod *= *c,
                    _ => {
                        return verify_err!(
                            loc,
                            MktVerifyErr::EventTriggerMismatch {
                                declared: declared.to_vec(),
                                computed: vec![],
                            }
                        );
                    }
                }
            }
            if zero_declared_prod != s.unreferenced_prod {
                return verify_err!(
                    loc,
                    MktVerifyErr::EventTriggerMismatch {
                        declared: declared.to_vec(),
                        computed: vec![DimTrigger::Uniform(s.unreferenced_prod)],
                    }
                );
            }
            for (i, dt) in s.div_triggers.iter().enumerate() {
                match dt {
                    Some(t) => computed.push(*t),
                    None => computed.push(declared[i]),
                }
            }
        }
    }
    Ok(computed)
}

// =======================================================================
// Targeted Tests (one per named bug class)
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        attributes::{
            BoundsAttr, EventCoordAttr, EventTriggerAttr, OobFill, RoleConfigAttr, RoleKind,
            TileOffsetAttr, TileOffsetEntry,
        },
        types::{EventType, GBufferType, PageType, TileType},
    };
    use common::{DType, Device, Dim};
    use pliron::{
        combine::Parser, ident, operation::Operation, parsable::state_stream_from_iterator,
        printable::Printable,
    };

    fn roundtrip_and_verify(ctx: &mut Context, graph: MktGraphOp) -> Result<()> {
        verify_mkt_graph(ctx, graph)?;
        let printed = graph.get_operation().disp(ctx).to_string();
        let parsed_op = {
            let mut stream = state_stream_from_iterator(
                printed.chars(),
                pliron::parsable::State::new(ctx, pliron::location::Source::InMemory),
            );
            let parsed = Operation::top_level_parser()
                .parse_stream(&mut stream)
                .into_result();
            parsed
                .unwrap_or_else(|e| {
                    panic!("failed to parse printed mkt.graph:\n{printed}\nerr: {e:?}")
                })
                .0
        };
        let parsed_graph =
            Operation::get_op::<MktGraphOp>(parsed_op, ctx).expect("parsed op is mkt.graph");
        verify_mkt_graph(ctx, parsed_graph)
    }

    struct MinimalStageB {
        graph: MktGraphOp,
        ev: EventFamilyOp,
        loader: RoleOp,
        consumer: RoleOp,
        storer: RoleOp,
    }

    fn build_minimal_stage_b(
        ctx: &mut Context,
        grid_n: i64,
        ch_depth: u32,
        loader_iters: i64,
        consumer_iters: i64,
        triggers: Vec<DimTrigger>,
        sig_coord: EventCoordAttr,
    ) -> MinimalStageB {
        let gpu0 = Device::Gpu(0);
        let gbuf_in = GBufferType::get(
            ctx,
            vec![Dim::sym("B"), Dim::Static(4096)],
            DType::F16,
            gpu0,
        );
        let gbuf_out = GBufferType::get(
            ctx,
            vec![Dim::sym("B"), Dim::Static(4096)],
            DType::F16,
            gpu0,
        );
        let graph =
            MktGraphOp::new(ctx, ident!("test_b"), vec![gbuf_in.into(), gbuf_out.into()]).unwrap();
        let entry = graph.get_entry_block(ctx);
        let x_buf = entry.deref(ctx).get_argument(0);
        let y_buf = entry.deref(ctx).get_argument(1);

        let ev_ty = EventType::get(
            ctx,
            vec![BoundExpr::cdiv_sym("B", 128), BoundExpr::Static(grid_n)],
        );
        let ev = EventFamilyOp::new(ctx, ev_ty, EventTriggerAttr::new(triggers)).unwrap();
        ev.get_operation().insert_at_back(entry, ctx);
        let ev_val = ev.get_result_event(ctx);

        let task = TaskFamilyOp::new(
            ctx,
            ident!("t0"),
            vec![x_buf, y_buf, ev_val],
            BoundsAttr::new(vec![
                BoundExpr::cdiv_sym("B", 128),
                BoundExpr::Static(grid_n),
            ]),
        )
        .unwrap();
        task.get_operation().insert_at_back(entry, ctx);
        let tbody = task.get_body_block(ctx);
        let c0 = tbody.deref(ctx).get_argument(0);
        let c1 = tbody.deref(ctx).get_argument(1);
        let tx_x = tbody.deref(ctx).get_argument(2);
        let tx_y = tbody.deref(ctx).get_argument(3);
        let tx_ev = tbody.deref(ctx).get_argument(4);

        let page_ty = PageType::get(ctx, vec![128, 64], DType::F16);
        let ch_in = ChannelOp::new(ctx, ch_depth, page_ty).unwrap();
        ch_in.get_operation().insert_at_back(tbody, ctx);
        let ch_out_page = PageType::get(ctx, vec![128, 128], DType::F16);
        let ch_out = ChannelOp::new(ctx, 2, ch_out_page).unwrap();
        ch_out.get_operation().insert_at_back(tbody, ctx);

        let ch_in_tx = ch_in.get_result_tx(ctx);
        let ch_in_rx = ch_in.get_result_rx(ctx);
        let ch_out_tx = ch_out.get_result_tx(ctx);
        let ch_out_rx = ch_out.get_result_rx(ctx);

        // @loader
        let loader = RoleOp::new(
            ctx,
            ident!("loader"),
            RoleConfigAttr::new(RoleKind::Loader, 1, 40),
            vec![c0, tx_x, ch_in_tx],
        )
        .unwrap();
        loader.get_operation().insert_at_back(tbody, ctx);
        {
            let lb = loader.get_entry_block(ctx);
            let lc0 = lb.deref(ctx).get_argument(0);
            let lx = lb.deref(ctx).get_argument(1);
            let ltx = lb.deref(ctx).get_argument(2);

            let for_op = ForOp::new(ctx, BoundExpr::Static(loader_iters), vec![]).unwrap();
            for_op.get_operation().insert_at_back(lb, ctx);
            let fb = for_op.get_body_block(ctx);
            let step = for_op.step_coord(ctx);

            let acq = ChAcquireOp::new(ctx, ltx).unwrap();
            acq.get_operation().insert_at_back(fb, ctx);
            let acq_p = acq.get_result_page(ctx);
            let ld = LoadAsyncOp::new(
                ctx,
                lx,
                acq_p,
                vec![lc0, step],
                TileOffsetAttr::new(vec![
                    TileOffsetEntry::Scaled {
                        arg_idx: 0,
                        stride: 128,
                    },
                    TileOffsetEntry::Scaled {
                        arg_idx: 1,
                        stride: 64,
                    },
                ]),
                OobFill::Zero,
            )
            .unwrap();
            ld.get_operation().insert_at_back(fb, ctx);
            let ld_p = ld.get_result_page(ctx);
            let ld_t = ld.get_result_token(ctx);
            let push = ChPushAsyncOp::new(ctx, ltx, ld_p, ld_t).unwrap();
            push.get_operation().insert_at_back(fb, ctx);
            YieldOp::new(ctx, vec![])
                .get_operation()
                .insert_at_back(fb, ctx);
            RoleEndOp::new(ctx).get_operation().insert_at_back(lb, ctx);
        }

        // @consumer
        let consumer = RoleOp::new(
            ctx,
            ident!("consumer"),
            RoleConfigAttr::new(RoleKind::Consumer, 8, 232),
            vec![ch_in_rx, ch_out_tx],
        )
        .unwrap();
        consumer.get_operation().insert_at_back(tbody, ctx);
        {
            let cb = consumer.get_entry_block(ctx);
            let crx = cb.deref(ctx).get_argument(0);
            let ctx_out = cb.deref(ctx).get_argument(1);

            let for_op = ForOp::new(ctx, BoundExpr::Static(consumer_iters), vec![]).unwrap();
            for_op.get_operation().insert_at_back(cb, ctx);
            let fb = for_op.get_body_block(ctx);
            let pop = ChPopOp::new(ctx, crx).unwrap();
            pop.get_operation().insert_at_back(fb, ctx);
            let pop_p = pop.get_result_page(ctx);
            let rel = ChReleaseOp::new(ctx, crx, pop_p).unwrap();
            rel.get_operation().insert_at_back(fb, ctx);
            YieldOp::new(ctx, vec![])
                .get_operation()
                .insert_at_back(fb, ctx);

            let tile_ty = TileType::get(ctx, vec![128, 128], DType::F16);
            let z = TileZeroOp::new(ctx, tile_ty);
            z.get_operation().insert_at_back(cb, ctx);
            let z_val = z.get_result_res(ctx);
            let acq = ChAcquireOp::new(ctx, ctx_out).unwrap();
            acq.get_operation().insert_at_back(cb, ctx);
            let acq_p = acq.get_result_page(ctx);
            let wp = WritePageOp::new(ctx, z_val, acq_p).unwrap();
            wp.get_operation().insert_at_back(cb, ctx);
            let wp_p = wp.get_result_out_page(ctx);
            let push = ChPushOp::new(ctx, ctx_out, wp_p).unwrap();
            push.get_operation().insert_at_back(cb, ctx);
            RoleEndOp::new(ctx).get_operation().insert_at_back(cb, ctx);
        }

        // @storer
        let storer = RoleOp::new(
            ctx,
            ident!("storer"),
            RoleConfigAttr::new(RoleKind::Storer, 1, 40),
            vec![c0, c1, tx_y, tx_ev, ch_out_rx],
        )
        .unwrap();
        storer.get_operation().insert_at_back(tbody, ctx);
        {
            let sb = storer.get_entry_block(ctx);
            let sc0 = sb.deref(ctx).get_argument(0);
            let sc1 = sb.deref(ctx).get_argument(1);
            let sy = sb.deref(ctx).get_argument(2);
            let sev = sb.deref(ctx).get_argument(3);
            let srx = sb.deref(ctx).get_argument(4);

            let pop = ChPopOp::new(ctx, srx).unwrap();
            pop.get_operation().insert_at_back(sb, ctx);
            let pop_p = pop.get_result_page(ctx);
            let st = StoreAsyncOp::new(
                ctx,
                pop_p,
                sy,
                vec![sc0, sc1],
                TileOffsetAttr::new(vec![
                    TileOffsetEntry::Scaled {
                        arg_idx: 0,
                        stride: 128,
                    },
                    TileOffsetEntry::Scaled {
                        arg_idx: 1,
                        stride: 128,
                    },
                ]),
            )
            .unwrap();
            st.get_operation().insert_at_back(sb, ctx);
            let st_t = st.get_result_token(ctx);
            let st_p = st.get_result_page(ctx);
            let wt = WaitOp::new(ctx, st_t, vec![st_p]).unwrap();
            wt.get_operation().insert_at_back(sb, ctx);
            let wt_p = wt.get_operation().deref(ctx).get_result(0);
            let rel = ChReleaseOp::new(ctx, srx, wt_p).unwrap();
            rel.get_operation().insert_at_back(sb, ctx);
            let sig = EventSignalOp::new(ctx, sev, vec![sc0, sc1], sig_coord).unwrap();
            sig.get_operation().insert_at_back(sb, ctx);
            RoleEndOp::new(ctx).get_operation().insert_at_back(sb, ctx);
        }

        YieldOp::new(ctx, vec![])
            .get_operation()
            .insert_at_back(tbody, ctx);

        MinimalStageB {
            graph,
            ev,
            loader,
            consumer,
            storer,
        }
    }

    #[test]
    fn valid_stage_b_roundtrips_and_verifies() {
        let mut ctx = Context::new();
        let m = build_minimal_stage_b(
            &mut ctx,
            32,
            4,
            64,
            64,
            vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)],
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 1,
                },
            ]),
        );
        roundtrip_and_verify(&mut ctx, m.graph).unwrap();
    }

    #[test]
    fn t1_rejects_self_loop_channel_and_mixed_task() {
        let mut ctx = Context::new();
        let gbuf = GBufferType::get(
            &ctx,
            vec![Dim::Static(128), Dim::Static(128)],
            DType::F16,
            Device::Gpu(0),
        );
        let graph = MktGraphOp::new(&mut ctx, ident!("bad_t1"), vec![gbuf.into()]).unwrap();
        let entry = graph.get_entry_block(&ctx);
        let x = entry.deref(&ctx).get_argument(0);

        let task = TaskFamilyOp::new(
            &mut ctx,
            ident!("t0"),
            vec![x],
            BoundsAttr::new(vec![BoundExpr::Static(1), BoundExpr::Static(1)]),
        )
        .unwrap();
        task.get_operation().insert_at_back(entry, &ctx);
        let tbody = task.get_body_block(&ctx);

        let page_ty = PageType::get(&ctx, vec![128, 128], DType::F16);
        let ch = ChannelOp::new(&mut ctx, 2, page_ty).unwrap();
        ch.get_operation().insert_at_back(tbody, &ctx);
        let tx = ch.get_result_tx(&ctx);
        let rx = ch.get_result_rx(&ctx);
        let role = RoleOp::new(
            &mut ctx,
            ident!("self_role"),
            RoleConfigAttr::new(RoleKind::Consumer, 4, 128),
            vec![tx, rx],
        )
        .unwrap();
        role.get_operation().insert_at_back(tbody, &ctx);
        let rb = role.get_entry_block(&ctx);
        RoleEndOp::new(&mut ctx)
            .get_operation()
            .insert_at_back(rb, &ctx);
        YieldOp::new(&mut ctx, vec![])
            .get_operation()
            .insert_at_back(tbody, &ctx);

        let err = verify_mkt_graph(&ctx, graph).unwrap_err();
        assert!(err.to_string().contains("same mkt.role"), "{err}");

        let tile_ty = TileType::get(&ctx, vec![128, 128], DType::F16);
        let z = TileZeroOp::new(&mut ctx, tile_ty);
        z.get_operation().insert_at_front(tbody, &ctx);
        let err = verify_mkt_graph(&ctx, graph).unwrap_err();
        assert!(err.to_string().contains("mixes Stage-A"), "{err}");
    }

    #[test]
    fn t2_rejects_leaked_page_and_double_release() {
        let mut ctx = Context::new();
        let m = build_minimal_stage_b(
            &mut ctx,
            32,
            4,
            64,
            64,
            vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)],
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 1,
                },
            ]),
        );

        let cb = m.consumer.get_entry_block(&ctx);
        let ctx_out = cb.deref(&ctx).get_argument(1);
        let leaked = ChAcquireOp::new(&mut ctx, ctx_out).unwrap();
        leaked.get_operation().insert_at_front(cb, &ctx);
        let err = verify_mkt_graph(&ctx, m.graph).unwrap_err();
        assert!(err.to_string().contains("leaked"), "{err}");

        let leaked_p = leaked.get_result_page(&ctx);
        let p1 = ChPushOp::new(&mut ctx, ctx_out, leaked_p).unwrap();
        let p2 = ChPushOp::new(&mut ctx, ctx_out, leaked_p).unwrap();
        p1.get_operation()
            .insert_after(&ctx, leaked.get_operation());
        p2.get_operation().insert_after(&ctx, p1.get_operation());
        let err = verify_mkt_graph(&ctx, m.graph).unwrap_err();
        assert!(err.to_string().contains("used 2 times"), "{err}");
    }

    #[test]
    fn t3_rejects_rate_mismatch_and_capacity_self_deadlock() {
        let mut ctx = Context::new();
        let m = build_minimal_stage_b(
            &mut ctx,
            32,
            4,
            64,
            32,
            vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)],
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 1,
                },
            ]),
        );
        let err = verify_mkt_graph(&ctx, m.graph).unwrap_err();
        assert!(
            err.to_string().contains("push rate does not match"),
            "{err}"
        );

        let mut ctx2 = Context::new();
        let m2 = build_minimal_stage_b(
            &mut ctx2,
            32,
            1,
            64,
            64,
            vec![DimTrigger::Uniform(1), DimTrigger::Uniform(1)],
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 1,
                },
            ]),
        );
        let lb = m2.loader.get_entry_block(&ctx2);
        let ltx = lb.deref(&ctx2).get_argument(2);
        let a1 = ChAcquireOp::new(&mut ctx2, ltx).unwrap();
        let a2 = ChAcquireOp::new(&mut ctx2, ltx).unwrap();
        let a1_p = a1.get_result_page(&ctx2);
        let a2_p = a2.get_result_page(&ctx2);
        let p1 = ChPushOp::new(&mut ctx2, ltx, a1_p).unwrap();
        let p2 = ChPushOp::new(&mut ctx2, ltx, a2_p).unwrap();
        a1.get_operation().insert_at_front(lb, &ctx2);
        a2.get_operation().insert_after(&ctx2, a1.get_operation());
        p1.get_operation().insert_after(&ctx2, a2.get_operation());
        p2.get_operation().insert_after(&ctx2, p1.get_operation());
        let err = verify_mkt_graph(&ctx2, m2.graph).unwrap_err();
        assert!(err.to_string().contains("self-deadlock"), "{err}");
    }

    #[test]
    fn t4_rejects_wrong_trigger_count_and_signal_before_store_wait() {
        let mut ctx = Context::new();
        let m = build_minimal_stage_b(
            &mut ctx,
            5,
            4,
            64,
            64,
            vec![DimTrigger::Uniform(1), DimTrigger::Uniform(2)],
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 2,
                },
            ]),
        );
        let err = verify_mkt_graph(&ctx, m.graph).unwrap_err();
        assert!(
            err.to_string().contains("do not match static producer"),
            "{err}"
        );

        m.ev.set_attr_triggers(
            &ctx,
            EventTriggerAttr::new(vec![
                DimTrigger::Uniform(1),
                DimTrigger::WithTail {
                    interior: 2,
                    tail: 1,
                },
            ]),
        );
        verify_mkt_graph(&ctx, m.graph).unwrap();

        let sb = m.storer.get_entry_block(&ctx);
        let ops: Vec<Ptr<Operation>> = sb.deref(&ctx).iter(&ctx).collect();
        let store_op = ops[1];
        let sig_op = ops[4];
        sig_op.unlink(&ctx);
        sig_op.insert_after(&ctx, store_op);
        let err = verify_mkt_graph(&ctx, m.graph).unwrap_err();
        assert!(err.to_string().contains("precedes HBM store"), "{err}");
    }

    #[test]
    fn t4_rejects_event_cycle_and_load_before_wait() {
        let mut ctx = Context::new();
        let gbuf_ty = GBufferType::get(
            &ctx,
            vec![Dim::Static(128), Dim::Static(128)],
            DType::F16,
            Device::Gpu(0),
        );
        let graph = MktGraphOp::new(&mut ctx, ident!("bad_t4"), vec![gbuf_ty.into()]).unwrap();
        let entry = graph.get_entry_block(&ctx);
        let x_buf = entry.deref(&ctx).get_argument(0);

        let mid = AllocaOp::new(&mut ctx, gbuf_ty);
        mid.get_operation().insert_at_back(entry, &ctx);
        let mid_buf = mid.get_result_buf(&ctx);

        let ev_ty = EventType::get(&ctx, vec![BoundExpr::Static(1)]);
        let ev1 = EventFamilyOp::new(
            &mut ctx,
            ev_ty,
            EventTriggerAttr::new(vec![DimTrigger::Uniform(1)]),
        )
        .unwrap();
        ev1.get_operation().insert_at_back(entry, &ctx);
        let ev1_val = ev1.get_result_event(&ctx);

        let ev2 = EventFamilyOp::new(
            &mut ctx,
            ev_ty,
            EventTriggerAttr::new(vec![DimTrigger::Uniform(1)]),
        )
        .unwrap();
        ev2.get_operation().insert_at_back(entry, &ctx);
        let ev2_val = ev2.get_result_event(&ctx);

        let c_map = EventCoordAttr::new(vec![EventCoordEntry::Div {
            arg_idx: 0,
            divisor: 1,
        }]);
        let off = TileOffsetAttr::new(vec![
            TileOffsetEntry::Scaled {
                arg_idx: 0,
                stride: 128,
            },
            TileOffsetEntry::Scaled {
                arg_idx: 1,
                stride: 128,
            },
        ]);

        let t0 = TaskFamilyOp::new(
            &mut ctx,
            ident!("t0"),
            vec![x_buf, mid_buf, ev1_val],
            BoundsAttr::new(vec![BoundExpr::Static(1), BoundExpr::Static(1)]),
        )
        .unwrap();
        t0.get_operation().insert_at_back(entry, &ctx);
        {
            let b = t0.get_body_block(&ctx);
            let (c0, c1, _x, m, e1) = (
                b.deref(&ctx).get_argument(0),
                b.deref(&ctx).get_argument(1),
                b.deref(&ctx).get_argument(2),
                b.deref(&ctx).get_argument(3),
                b.deref(&ctx).get_argument(4),
            );
            let tile_ty = TileType::get(&ctx, vec![128, 128], DType::F16);
            let z = TileZeroOp::new(&mut ctx, tile_ty);
            z.get_operation().insert_at_back(b, &ctx);
            let z_val = z.get_result_res(&ctx);
            let st = StoreTileOp::new(&mut ctx, z_val, m, vec![c0, c1], off.clone()).unwrap();
            st.get_operation().insert_at_back(b, &ctx);
            let sig = EventSignalOp::new(&mut ctx, e1, vec![c0], c_map.clone()).unwrap();
            sig.get_operation().insert_at_back(b, &ctx);
            YieldOp::new(&mut ctx, vec![])
                .get_operation()
                .insert_at_back(b, &ctx);
        }

        let t1 = TaskFamilyOp::new(
            &mut ctx,
            ident!("t1"),
            vec![mid_buf, ev1_val, ev2_val],
            BoundsAttr::new(vec![BoundExpr::Static(1), BoundExpr::Static(1)]),
        )
        .unwrap();
        t1.get_operation().insert_at_back(entry, &ctx);
        {
            let b = t1.get_body_block(&ctx);
            let (c0, c1, m, e1, e2) = (
                b.deref(&ctx).get_argument(0),
                b.deref(&ctx).get_argument(1),
                b.deref(&ctx).get_argument(2),
                b.deref(&ctx).get_argument(3),
                b.deref(&ctx).get_argument(4),
            );
            let tile_ty = TileType::get(&ctx, vec![128, 128], DType::F16);
            let ld =
                LoadTileOp::new(&mut ctx, m, vec![c0, c1], off, OobFill::Zero, tile_ty).unwrap();
            ld.get_operation().insert_at_back(b, &ctx);
            let wt = EventWaitOp::new(&mut ctx, e1, vec![c0], c_map.clone()).unwrap();
            wt.get_operation().insert_at_back(b, &ctx);
            let sig = EventSignalOp::new(&mut ctx, e2, vec![c0], c_map.clone()).unwrap();
            sig.get_operation().insert_at_back(b, &ctx);
            YieldOp::new(&mut ctx, vec![])
                .get_operation()
                .insert_at_back(b, &ctx);
        }

        let err = verify_mkt_graph(&ctx, graph).unwrap_err();
        assert!(err.to_string().contains("precedes mkt.event_wait"), "{err}");

        let t0_cyc = TaskFamilyOp::new(
            &mut ctx,
            ident!("t0_cyc"),
            vec![mid_buf, ev1_val, ev2_val],
            BoundsAttr::new(vec![BoundExpr::Static(1), BoundExpr::Static(1)]),
        )
        .unwrap();
        t0_cyc.get_operation().insert_at_back(entry, &ctx);
        {
            let b = t0_cyc.get_body_block(&ctx);
            let (c0, e1, e2) = (
                b.deref(&ctx).get_argument(0),
                b.deref(&ctx).get_argument(3),
                b.deref(&ctx).get_argument(4),
            );
            EventWaitOp::new(&mut ctx, e2, vec![c0], c_map.clone())
                .unwrap()
                .get_operation()
                .insert_at_back(b, &ctx);
            EventSignalOp::new(&mut ctx, e1, vec![c0], c_map)
                .unwrap()
                .get_operation()
                .insert_at_back(b, &ctx);
            YieldOp::new(&mut ctx, vec![])
                .get_operation()
                .insert_at_back(b, &ctx);
        }
        let err = verify_mkt_graph(&ctx, graph).unwrap_err();
        assert!(err.to_string().contains("cycle"), "{err}");
    }
}
