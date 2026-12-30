//! The verifier of an `mkt.graph`: no races, no deadlocks, no misuse of SMEM pages.
//!
//! It takes Tasks in Stage A and in Stage B. The rules, and where each one is checked:
//!
//! | Rule | Says | Where |
//! | --- | --- | --- |
//! | T1 | A Task is wholly in Stage A or wholly in Stage B. Roles share values only through channels, and each end of a channel belongs to one role. | here, and the verifiers of `mkt.tasks` and `mkt.role` |
//! | T2 | A page or token is used exactly once, in order, and never while a transfer or an MMA still uses it. | `verify/linear.rs` |
//! | T3 | The roles of a Task always finish and leave their channels empty. | `verify/progress.rs` |
//! | T4 | A buffer has one writer, which is the caller for an input and a Task for any other, every Event fires, and a load waits for every tile that it touches. | `verify/hbm.rs`, on what `verify/accesses.rs` collects |
//! | T5 | Sizes, counts, strides, divisors and budgets are positive. | the verifiers of ops, types and attributes |
//!
//! A graph that passes is safe for every positive value of the symbolic sizes. This assumes that
//! all CTAs of the megakernel are resident at the same time, and that each SM runs its Tasks of one
//! `mkt.tasks` before those of the next one.

mod accesses;
mod hbm;
mod linear;
mod progress;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use common::TypeExt;
use dialect_mks::DimTriggerCount;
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
    ops::{
        AllocBufferOp, ChannelAcquireOp, ChannelOp, ChannelPopOp, ChannelPushAsyncOp,
        ChannelPushOp, ChannelReleaseOp, EventSignalOp, EventWaitOp, EventsOp, ForOp, GraphOp,
        LoadAsyncOp, LoadTileOp, MmaAsyncOp, MmaOp, PartStepOp, ReadIndexOp, ReadPageOp, RoleEndOp,
        RoleOp, StoreAsyncOp, StoreTileOp, StructuredTaskOpInterface, TasksOp, TileZeroOp, WaitOp,
        WritePageOp, YieldOp, is_tile_math,
    },
    types::ChannelTxType,
};
use accesses::TaskAccesses;

// =======================================================================
// Errors
// =======================================================================

/// A graph breaks one of the rules T1 to T4. (T5 is [`TypeErr`](crate::TypeErr) and
/// [`AttrErr`](crate::AttrErr).)
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphVerifyErr {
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
    #[error("T4: a store writes to an input, which may only be read or updated in place")]
    StoreToInput,
    #[error("T4: no Task writes output {index} of the graph")]
    UnwrittenOutput { index: usize },
    #[error("T4: an HBM buffer is written by more than one store")]
    MultipleWriters,
    #[error("T4: store tiles do not cover the buffer exactly once")]
    StoreNotAPartition,
    #[error("T4: mkt.part_step needs a static grid axis and a loop of as many steps as it says")]
    PartStepMismatch,
    #[error("T4: `{op_name}` inside mkt.for would run once per iteration")]
    RepeatedHbmWrite { op_name: String },

    // -- T4: Events --
    #[error("T4: mkt.events has no mkt.event_signal producer")]
    EventWithoutSignaler,
    #[error("T4: mkt.events has more than one mkt.event_signal")]
    MultipleSignalers,
    #[error("T4: mkt.events bounds do not match the Events its producer signals")]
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
    #[error("T4: more Tasks signal one Event than a trigger count can hold")]
    TooManySignals,
    #[error("T4: mkt.event_wait must come after the mkt.tasks that signals its Event")]
    WaitBeforeProducer,
    #[error("T4: mkt.event_wait can name an Event past the bounds of its mkt.events")]
    WaitOutOfBounds,

    // -- T4: ordering --
    #[error("T4: mkt.event_signal precedes HBM store (or store wait) in the same task/role")]
    SignalBeforeStoreComplete,
    #[error("T4: HBM load reads an mkt.alloca buffer that no Task writes")]
    ReadOfUnwrittenBuffer,
    #[error("T4: a buffer updated in place must be an input that no other op touches")]
    UpdatedBufferIsShared,
    #[error("T4: an mkt.tasks cannot load from a buffer it also stores to")]
    TaskReadsOwnOutput,
    #[error("T4: a position from mkt.read_index can only say where a load reads")]
    MisusedReadIndex,
    #[error("T4: no earlier mkt.event_wait guarantees that every tile this load touches is stored")]
    LoadNotCovered,
}

fn op_id_string(ctx: &Context, op: Ptr<Operation>) -> String {
    Operation::get_opid(op, ctx).to_string()
}

// =======================================================================
// Entry Points
// =======================================================================

/// Whether the Tasks of `tasks` are in Stage B: their body has channels or roles.
pub fn is_task_warp_specialized(ctx: &Context, tasks: TasksOp) -> bool {
    let mut ops = tasks.get_body_block(ctx).deref(ctx).iter(ctx);
    ops.any(|op| Operation::is_op::<ChannelOp>(op, ctx) || Operation::is_op::<RoleOp>(op, ctx))
}

/// Whether the Tasks of `tasks` run a structured op such as `mkt.decode_attn`. Warp specialization
/// leaves them in Stage A.
pub fn is_task_structured(ctx: &Context, tasks: TasksOp) -> bool {
    let mut ops = tasks.get_body_block(ctx).deref(ctx).iter(ctx);
    ops.any(|op| is_structured_task_op(ctx, op))
}

/// Whether the Tasks of `tasks`, in Stage A, multiply matrices. Warp specialization is for these.
pub fn is_task_product(ctx: &Context, tasks: TasksOp) -> bool {
    let is_mma = |op: Ptr<Operation>| Operation::is_op::<MmaOp>(op, ctx);
    let body = tasks.get_body_block(ctx).deref(ctx);
    body.iter(ctx)
        .any(|op| match Operation::get_op::<ForOp>(op, ctx) {
            Some(for_op) => for_op.get_body_block(ctx).deref(ctx).iter(ctx).any(is_mma),
            None => is_mma(op),
        })
}

fn is_structured_task_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_impls::<dyn StructuredTaskOpInterface>(&*Operation::get_op_dyn(op, ctx))
}

/// Checks `graph` against the rules T1 to T5.
///
/// # Errors
///
/// Returns the first violation: a [`GraphVerifyErr`], or the error of an op, type or attribute.
pub fn verify_mkt_graph(ctx: &Context, graph: GraphOp) -> Result<()> {
    // The verifiers of ops, types and attributes, and that every value is defined before its use.
    verify_operation(graph.get_operation(), ctx)?;

    let mut events: Vec<EventsOp> = Vec::new();
    let mut tasks: Vec<TaskAccesses> = Vec::new();

    for op in graph.get_entry_block(ctx).deref(ctx).iter(ctx) {
        if Operation::is_op::<AllocBufferOp>(op, ctx) {
            continue;
        }
        if let Some(ev) = Operation::get_op::<EventsOp>(op, ctx) {
            events.push(ev);
        } else if let Some(task) = Operation::get_op::<TasksOp>(op, ctx) {
            tasks.push(verify_task(ctx, task)?);
        } else {
            let op_name = op_id_string(ctx, op);
            return verify_err!(
                op.deref(ctx).loc().clone(),
                GraphVerifyErr::UnexpectedGraphOp { op_name }
            );
        }
    }

    hbm::verify_hbm(ctx, graph, &events, &tasks)
}

// =======================================================================
// T1 to T3: One `mkt.tasks`
// =======================================================================

/// Checks T1 to T3 for `tasks`, and collects its accesses to HBM for T4.
fn verify_task(ctx: &Context, tasks: TasksOp) -> Result<TaskAccesses> {
    let roles = if is_task_warp_specialized(ctx, tasks) {
        verify_stage_b_task(ctx, tasks)?
    } else {
        check_op_kinds(ctx, tasks.get_body_block(ctx), is_stage_a_op, |op_name| {
            GraphVerifyErr::UnexpectedStageAOp { op_name }
        })?;
        Vec::new()
    };
    TaskAccesses::collect(ctx, tasks, &roles)
}

/// A role and the ends of channels that it has.
struct RoleEndpoints {
    name: String,
    entry: Ptr<BasicBlock>,
    /// From the block argument for the end of a channel to the index of the channel.
    channels: HashMap<Value, usize>,
}

/// Checks T1 to T3 for `tasks` in Stage B, and returns its roles.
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
                GraphVerifyErr::MixedTaskSpecialization
            );
        }
    }

    let mut endpoints: Vec<RoleEndpoints> = roles
        .iter()
        .map(|role| RoleEndpoints {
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
            return verify_err!(ch.loc(ctx), GraphVerifyErr::ChannelSelfLoop);
        }
        endpoints[tx_role].channels.insert(tx_arg, idx);
        endpoints[rx_role].channels.insert(rx_arg, idx);
        depths.push(ChannelTxType::of_value(ctx, tx)?.depth());
    }

    for role in &endpoints {
        check_op_kinds(ctx, role.entry, is_stage_b_op, |op_name| {
            GraphVerifyErr::UnexpectedStageBOp { op_name }
        })?;
        linear::verify_role_linearity(ctx, role.entry)?;
    }
    progress::verify_progress(ctx, &endpoints, &depths, task.loc(ctx))?;
    Ok(roles)
}

/// The index of the one role that gets `endpoint`, and the block argument that stands for it there.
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
            GraphVerifyErr::ChannelEndpointNotExclusive {
                endpoint: which,
                uses
            }
        ),
    }
}

/// Checks that every op in `block` and in its loops is `allowed`. If one is not, `unexpected` makes
/// the error from its name.
fn check_op_kinds(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    allowed: fn(&Context, Ptr<Operation>) -> bool,
    unexpected: fn(String) -> GraphVerifyErr,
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

/// Whether a Stage A Task and a role may both contain `op`.
fn is_shared_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<YieldOp>(op, ctx)
        || Operation::is_op::<TileZeroOp>(op, ctx)
        || is_tile_math(ctx, op)
        || Operation::is_op::<EventWaitOp>(op, ctx)
        || Operation::is_op::<EventSignalOp>(op, ctx)
        || Operation::is_op::<PartStepOp>(op, ctx)
        || Operation::is_op::<ReadIndexOp>(op, ctx)
        || Operation::is_op::<StoreTileOp>(op, ctx)
        || Operation::is_op::<MmaOp>(op, ctx)
}

fn is_stage_a_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    is_shared_op(ctx, op)
        || Operation::is_op::<LoadTileOp>(op, ctx)
        || is_structured_task_op(ctx, op)
}

fn is_stage_b_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    is_shared_op(ctx, op)
        || Operation::is_op::<RoleEndOp>(op, ctx)
        || Operation::is_op::<ChannelAcquireOp>(op, ctx)
        || Operation::is_op::<ChannelPushOp>(op, ctx)
        || Operation::is_op::<ChannelPushAsyncOp>(op, ctx)
        || Operation::is_op::<ChannelPopOp>(op, ctx)
        || Operation::is_op::<ChannelReleaseOp>(op, ctx)
        || Operation::is_op::<LoadAsyncOp>(op, ctx)
        || Operation::is_op::<StoreAsyncOp>(op, ctx)
        || Operation::is_op::<MmaAsyncOp>(op, ctx)
        || Operation::is_op::<WritePageOp>(op, ctx)
        || Operation::is_op::<ReadPageOp>(op, ctx)
        || Operation::is_op::<WaitOp>(op, ctx)
}
