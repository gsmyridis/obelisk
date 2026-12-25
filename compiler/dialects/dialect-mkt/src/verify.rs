//! Target-neutral static safety and progress verifier for `mkt` (`verify_mkt_graph`).
//!
//! Works on both stages: unspecialized Tasks (Stage A) and Tasks split into roles,
//! channels and pages (Stage B). Each rule lives in its own pass over the IR:
//!
//! - **T1** (this file): graph structure, role isolation, and channel endpoints
//!   owned by exactly one role each.
//! - **T2** ([`linear`]): pages and tokens are used once, in order, and never while
//!   a transfer or an MMA still owns them.
//! - **T3** ([`progress`]): the roles of a Task always finish and leave their
//!   channels empty.
//! - **T4** ([`hbm`]): one writer per buffer, Events that always fire, and waits
//!   that cover every tile a load touches.
//! - **T5**: positive sizes, budgets, strides and divisors, checked by the
//!   op, type and attribute verifiers.
//!
//! The result holds for every positive value of the symbolic sizes, assuming that
//! every CTA of the megakernel is resident at the same time and that each one runs
//! its Task families in program order.

mod hbm;
mod linear;
mod progress;

use std::collections::{HashMap, HashSet};

use common::TypeExt;
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    op::{Op, op_impls},
    operation::{Operation, verify_operation},
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::DimTriggerCount,
    ops::{
        AllocaOp, ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ChannelOp,
        EventSignalOp, EventWaitOp, EventsOp, ForOp, GraphOp, LoadAsyncOp, LoadTileOp, MmaAsyncOp,
        MmaOp, ReadPageOp, RoleEndOp, RoleOp, StoreAsyncOp, StoreTileOp, StructuredTaskOpInterface,
        TasksOp, TileZeroOp, WaitOp, WritePageOp, YieldOp, is_tile_math,
    },
    types::ChannelTxType,
};
use hbm::{Coord, Scope, TaskAccesses};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MktVerifyErr {
    // -- T1 --
    #[error("T1: unexpected op `{op_name}` directly inside mkt.graph")]
    UnexpectedGraphOp { op_name: String },
    #[error("T1: mkt.tasks mixes Stage-A ops with Stage-B channels/roles")]
    MixedTaskSpecialization,
    #[error("T1: unexpected op `{op_name}` inside Stage-A mkt.tasks")]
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
    #[error("T2: `{op_name}`: {detail}")]
    InvalidPageLifecycle {
        op_name: String,
        detail: &'static str,
    },
    #[error("T2: `{op_name}` returns a page to a channel endpoint it was not taken from")]
    PageChannelMismatch { op_name: String },
    #[error("T2: `{op_name}` cannot consume a page or token")]
    InvalidLinearConsumer { op_name: String },

    // -- T3 --
    #[error("T3: roles deadlock: {blocked}")]
    ChannelDeadlock { blocked: String },
    #[error("T3: channel {channel} still holds pages when every role has finished")]
    ChannelNotDrained { channel: usize },

    // -- T4: writes --
    #[error("T4: an HBM buffer is written by more than one store")]
    MultipleWriters,
    #[error("T4: store tiles do not cover the buffer exactly once")]
    StoreNotAPartition,
    #[error("T4: `{op_name}` inside mkt.for would run once per iteration")]
    RepeatedHbmWrite { op_name: String },

    // -- T4: Events --
    #[error("T4: mkt.events has no mkt.event_signal producer")]
    EventWithoutSignaler,
    #[error("T4: mkt.events has more than one mkt.event_signal")]
    MultipleSignalers,
    #[error("T4: mkt.events bounds do not match the instances its producer signals")]
    EventBoundsMismatch,
    #[error("T4: mkt.event_signal cannot divide symbolic grid bound by non-unit divisor {divisor}")]
    SymbolicNonUnitTrigger { divisor: u64 },
    #[error("T4: unreferenced symbolic grid dimension cannot collapse into a static Event trigger")]
    SymbolicUnreferencedGridDim,
    #[error("T4: mkt.events triggers {declared:?} do not match static producer count {computed:?}")]
    EventTriggerMismatch {
        declared: Vec<DimTriggerCount>,
        computed: Vec<DimTriggerCount>,
    },
    #[error("T4: mkt.event_wait must come after the Task family that signals its Event")]
    WaitBeforeProducer,
    #[error("T4: mkt.event_wait can name an instance past the Event's bounds")]
    WaitOutOfBounds,

    // -- T4: ordering --
    #[error("T4: mkt.event_signal precedes HBM store (or store wait) in the same task/role")]
    SignalBeforeStoreComplete,
    #[error("T4: HBM load reads an intermediate buffer that no Task writes")]
    ReadOfUnwrittenBuffer,
    #[error("T4: a buffer updated in place must be an input that no other op touches")]
    UpdatedBufferIsShared,
    #[error("T4: a Task family cannot load from a buffer it also stores to")]
    TaskReadsOwnOutput,
    #[error("T4: no earlier mkt.event_wait guarantees that every tile this load touches is stored")]
    LoadNotCovered,
}

fn op_id_string(ctx: &Context, op: Ptr<Operation>) -> String {
    Operation::get_op_dyn(op, ctx).get_opid().to_string()
}

// =======================================================================
// Public entry points
// =======================================================================

/// Returns `true` if `task` is in Stage B (warp-specialized, containing at
/// least one `mkt.channel` or `mkt.role`), `false` if in Stage A.
pub fn is_task_warp_specialized(ctx: &Context, task: TasksOp) -> bool {
    let body = task.get_body_block(ctx);
    body.deref(ctx)
        .iter(ctx)
        .any(|op| Operation::is_op::<ChannelOp>(op, ctx) || Operation::is_op::<RoleOp>(op, ctx))
}

/// Returns `true` if the body of `task` is a structured op such as `mkt.decode_attn`.
/// `WarpSpecialize` leaves such a Task in Stage A.
pub fn is_task_structured(ctx: &Context, task: TasksOp) -> bool {
    let body = task.get_body_block(ctx);
    body.deref(ctx)
        .iter(ctx)
        .any(|op| is_structured_task_op(ctx, op))
}

fn is_structured_task_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_impls::<dyn StructuredTaskOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// Verifies a [`GraphOp`] (both Stage A and Stage B) against op-local
/// invariants and the safety and progress rules `T1–T5`.
pub fn verify_mkt_graph(ctx: &Context, graph: GraphOp) -> Result<()> {
    // Op/type/attribute verifiers (T5, isolation) and def-before-use.
    verify_operation(graph.get_operation(), ctx)?;

    let mut events: Vec<EventsOp> = Vec::new();
    let mut allocas: HashSet<Value> = HashSet::new();
    let mut tasks: Vec<TaskAccesses> = Vec::new();

    for op in graph.get_entry_block(ctx).deref(ctx).iter(ctx) {
        if let Some(alloc) = Operation::get_op::<AllocaOp>(op, ctx) {
            allocas.insert(alloc.get_result_buf(ctx));
        } else if let Some(ev) = Operation::get_op::<EventsOp>(op, ctx) {
            events.push(ev);
        } else if let Some(task) = Operation::get_op::<TasksOp>(op, ctx) {
            tasks.push(verify_task(ctx, task)?);
        } else {
            let op_name = op_id_string(ctx, op);
            return verify_err!(
                op.deref(ctx).loc().clone(),
                MktVerifyErr::UnexpectedGraphOp { op_name }
            );
        }
    }

    hbm::verify_hbm(ctx, &events, &allocas, &tasks)
}

// =======================================================================
// Per-Task verification (T1–T3) and HBM access collection
// =======================================================================

fn verify_task(ctx: &Context, task: TasksOp) -> Result<TaskAccesses> {
    let body = task.get_body_block(ctx);
    let grid = task
        .get_attr_grid(ctx)
        .expect("verified TasksOp has grid")
        .bounds()
        .to_vec();

    let mut scope = Scope::default();
    {
        let task_op = task.get_operation().deref(ctx);
        let b = body.deref(ctx);
        for (dim, bound) in grid.iter().cloned().enumerate() {
            scope
                .coords
                .insert(b.get_argument(dim), Coord::Grid { dim, bound });
        }
        for (inner_val, outer_val) in b.arguments().skip(grid.len()).zip(task_op.operands()) {
            scope.graph_vals.insert(inner_val, outer_val);
        }
    }

    let mut accesses = TaskAccesses::new(grid);
    if is_task_warp_specialized(ctx, task) {
        for role in verify_stage_b_task(ctx, task)? {
            let role_scope = scope.enter_role(ctx, role);
            accesses.collect(ctx, role.get_entry_block(ctx), role_scope)?;
        }
    } else {
        check_op_kinds(ctx, body, &is_stage_a_op, &|op_name| {
            MktVerifyErr::UnexpectedStageAOp { op_name }
        })?;
        accesses.collect(ctx, body, scope)?;
    }
    Ok(accesses)
}

impl Scope {
    /// Re-keys the Task's buffers, Events and coordinates by `role`'s block arguments.
    fn enter_role(&self, ctx: &Context, role: RoleOp) -> Scope {
        let role_op = role.get_operation().deref(ctx);
        let entry = role.get_entry_block(ctx).deref(ctx);
        let mut inner = Scope::default();
        for (outer_val, inner_val) in role_op.operands().zip(entry.arguments()) {
            if let Some(&g) = self.graph_vals.get(&outer_val) {
                inner.graph_vals.insert(inner_val, g);
            }
            if let Some(c) = self.coords.get(&outer_val) {
                inner.coords.insert(inner_val, c.clone());
            }
        }
        inner
    }
}

/// What the T3 check needs to know about one role.
struct RoleView {
    name: String,
    entry: Ptr<BasicBlock>,
    /// The role's channel endpoint arguments, mapped to channel indices.
    channels: HashMap<Value, usize>,
}

/// Checks T1–T3 for a warp-specialized Task and returns its roles.
fn verify_stage_b_task(ctx: &Context, task: TasksOp) -> Result<Vec<RoleOp>> {
    let mut channels: Vec<ChannelOp> = Vec::new();
    let mut roles: Vec<RoleOp> = Vec::new();
    for op in task.get_body_block(ctx).deref(ctx).iter(ctx) {
        if let Some(ch) = Operation::get_op::<ChannelOp>(op, ctx) {
            channels.push(ch);
        } else if let Some(role) = Operation::get_op::<RoleOp>(op, ctx) {
            roles.push(role);
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            return verify_err!(
                op.deref(ctx).loc().clone(),
                MktVerifyErr::MixedTaskSpecialization
            );
        }
    }

    let mut views: Vec<RoleView> = roles
        .iter()
        .map(|role| RoleView {
            name: role.get_symbol_name(ctx).to_string(),
            entry: role.get_entry_block(ctx),
            channels: HashMap::new(),
        })
        .collect();
    let mut depths = Vec::with_capacity(channels.len());
    for (idx, ch) in channels.iter().enumerate() {
        let tx = ch.get_result_tx(ctx);
        let (tx_role, tx_arg) = endpoint_owner(ctx, *ch, tx, "tx", &roles)?;
        let (rx_role, rx_arg) = endpoint_owner(ctx, *ch, ch.get_result_rx(ctx), "rx", &roles)?;
        if tx_role == rx_role {
            return verify_err!(ch.loc(ctx), MktVerifyErr::ChannelSelfLoop);
        }
        views[tx_role].channels.insert(tx_arg, idx);
        views[rx_role].channels.insert(rx_arg, idx);
        depths.push(ChannelTxType::of_value(ctx, tx)?.depth());
    }

    for view in &views {
        check_op_kinds(ctx, view.entry, &is_stage_b_op, &|op_name| {
            MktVerifyErr::UnexpectedStageBOp { op_name }
        })?;
        linear::verify_role_linearity(ctx, view.entry)?;
    }
    progress::verify_progress(ctx, &views, &depths, task.loc(ctx))?;
    Ok(roles)
}

/// The one role that `endpoint` is passed to, and the block argument it becomes there.
fn endpoint_owner(
    ctx: &Context,
    ch: ChannelOp,
    endpoint: Value,
    which: &'static str,
    roles: &[RoleOp],
) -> Result<(usize, Value)> {
    let owners: Vec<(usize, Value)> = roles
        .iter()
        .enumerate()
        .flat_map(|(idx, role)| {
            let role_op = role.get_operation().deref(ctx);
            let entry = role.get_entry_block(ctx).deref(ctx);
            role_op
                .operands()
                .zip(entry.arguments())
                .filter(|&(opd, _)| opd == endpoint)
                .map(|(_, arg)| (idx, arg))
                .collect::<Vec<_>>()
        })
        .collect();
    let uses = endpoint.num_uses(ctx);
    match owners[..] {
        [owner] if uses == 1 => Ok(owner),
        _ => verify_err!(
            ch.loc(ctx),
            MktVerifyErr::ChannelEndpointNotExclusive {
                endpoint: which,
                uses
            }
        ),
    }
}

fn check_op_kinds(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    allowed: &dyn Fn(&Context, Ptr<Operation>) -> bool,
    unexpected: &dyn Fn(String) -> MktVerifyErr,
) -> Result<()> {
    for op in block.deref(ctx).iter(ctx) {
        if let Some(f) = Operation::get_op::<ForOp>(op, ctx) {
            check_op_kinds(ctx, f.get_body_block(ctx), allowed, unexpected)?;
        } else if !allowed(ctx, op) {
            return verify_err!(
                op.deref(ctx).loc().clone(),
                unexpected(op_id_string(ctx, op))
            );
        }
    }
    Ok(())
}

fn is_shared_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<YieldOp>(op, ctx)
        || Operation::is_op::<TileZeroOp>(op, ctx)
        || is_tile_math(ctx, op)
        || Operation::is_op::<EventWaitOp>(op, ctx)
        || Operation::is_op::<EventSignalOp>(op, ctx)
}

fn is_stage_a_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    is_shared_op(ctx, op)
        || Operation::is_op::<LoadTileOp>(op, ctx)
        || Operation::is_op::<StoreTileOp>(op, ctx)
        || Operation::is_op::<MmaOp>(op, ctx)
        || is_structured_task_op(ctx, op)
}

fn is_stage_b_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    is_shared_op(ctx, op)
        || Operation::is_op::<RoleEndOp>(op, ctx)
        || Operation::is_op::<ChAcquireOp>(op, ctx)
        || Operation::is_op::<ChPushOp>(op, ctx)
        || Operation::is_op::<ChPushAsyncOp>(op, ctx)
        || Operation::is_op::<ChPopOp>(op, ctx)
        || Operation::is_op::<ChReleaseOp>(op, ctx)
        || Operation::is_op::<LoadAsyncOp>(op, ctx)
        || Operation::is_op::<StoreAsyncOp>(op, ctx)
        || Operation::is_op::<MmaAsyncOp>(op, ctx)
        || Operation::is_op::<WritePageOp>(op, ctx)
        || Operation::is_op::<ReadPageOp>(op, ctx)
        || Operation::is_op::<WaitOp>(op, ctx)
}

#[cfg(test)]
mod tests;
