//! **T3:** the roles of a Task always finish, and leave every channel empty.
//!
//! Roles only block on their channels, and each channel has one producer and one consumer. Such a
//! program is a Kahn process network with bounded buffers: whether it finishes does not depend on
//! how the roles are interleaved. So it is enough to find **one** order in which all of them
//! finish. The check runs the channel ops of all roles greedily.
//!
//! Loops are not unrolled, because a trip count may be symbolic. Loops that exchange pages run in
//! lock-step: they must have equal trip counts, and one step must leave every channel exactly as it
//! found it. By induction, any number of steps does the same.
//!
//! Event waits are ignored here. T4 makes sure that an Event depends only on Tasks that come earlier
//! in program order, and those finish without help from this one.

use std::collections::HashMap;

use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    location::Location,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};

use super::{GraphVerifyErr, RoleEndpoints};
use crate::{
    attributes::BoundExpr,
    ops::{
        ChannelAcquireOp, ChannelPopOp, ChannelPushAsyncOp, ChannelPushOp, ChannelReleaseOp, ForOp,
    },
};

/// What a role does to channel number `c`, or a loop of such actions.
enum Action {
    Acquire(usize),
    Push(usize),
    Pop(usize),
    Release(usize),
    Loop { bound: BoundExpr, body: Vec<Action> },
}

/// Where the `depth` slots of a channel are. The rest are free.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ChannelSlots {
    depth: u32,
    held_by_producer: u32,
    filled: u32,
    held_by_consumer: u32,
}

impl ChannelSlots {
    fn free(self) -> u32 {
        self.depth - self.held_by_producer - self.filled - self.held_by_consumer
    }

    fn is_empty(self) -> bool {
        self.free() == self.depth
    }
}

/// Checks T3 for one Stage B Task. `depths[c]` is the number of slots of channel `c`.
pub(super) fn verify_progress(
    ctx: &Context,
    roles: &[RoleEndpoints],
    depths: &[u32],
    loc: Location,
) -> Result<()> {
    let programs: Vec<Vec<Action>> = roles
        .iter()
        .map(|r| collect_actions(ctx, r.entry, &r.channels))
        .collect();
    let mut slots: Vec<ChannelSlots> = depths
        .iter()
        .map(|&depth| ChannelSlots {
            depth,
            held_by_producer: 0,
            filled: 0,
            held_by_consumer: 0,
        })
        .collect();

    let programs: Vec<&[Action]> = programs.iter().map(Vec::as_slice).collect();
    if let Err(stuck) = run(&programs, &mut slots) {
        let blocked = stuck
            .iter()
            .map(|(role, action)| format!("@{} at {action}", roles[*role].name))
            .collect::<Vec<_>>()
            .join(", ");
        return verify_err!(loc, GraphVerifyErr::ChannelDeadlock { blocked });
    }
    if let Some(channel) = slots.iter().position(|s| !s.is_empty()) {
        return verify_err!(loc, GraphVerifyErr::ChannelNotDrained { channel });
    }
    Ok(())
}

/// The channel actions of a role in program order. Loops without any are left out.
fn collect_actions(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    channels: &HashMap<Value, usize>,
) -> Vec<Action> {
    let mut actions = Vec::new();
    for op in block.deref(ctx).iter(ctx) {
        if let Some(o) = Operation::get_op::<ChannelAcquireOp>(op, ctx) {
            actions.push(Action::Acquire(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChannelPushOp>(op, ctx) {
            actions.push(Action::Push(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChannelPushAsyncOp>(op, ctx) {
            actions.push(Action::Push(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChannelPopOp>(op, ctx) {
            actions.push(Action::Pop(channels[&o.get_operand_rx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChannelReleaseOp>(op, ctx) {
            actions.push(Action::Release(channels[&o.get_operand_rx(ctx)]));
        } else if let Some(f) = Operation::get_op::<ForOp>(op, ctx) {
            let body = collect_actions(ctx, f.get_body_block(ctx), channels);
            if !body.is_empty() {
                let bound = f
                    .get_attr_bound(ctx)
                    .expect("verified ForOp has bound")
                    .bound()
                    .clone();
                actions.push(Action::Loop { bound, body });
            }
        }
    }
    actions
}

/// The roles that could not finish, each with the action where it stopped.
type Stuck = Vec<(usize, String)>;

/// Runs one program per role until all are done, or reports where they stopped.
fn run(programs: &[&[Action]], slots: &mut Vec<ChannelSlots>) -> std::result::Result<(), Stuck> {
    let mut pc = vec![0usize; programs.len()];
    loop {
        let mut progressed = false;
        for (role, program) in programs.iter().enumerate() {
            while program.get(pc[role]).is_some_and(|a| perform(a, slots)) {
                pc[role] += 1;
                progressed = true;
            }
        }
        let at: Vec<Option<&Action>> = programs.iter().zip(&pc).map(|(p, &i)| p.get(i)).collect();
        if at.iter().all(Option::is_none) {
            return Ok(());
        }
        // Every role is done, blocked, or in front of a loop.
        if let Some(group) = (0..at.len()).find_map(|seed| lockstep_group(&at, seed)) {
            let bodies: Vec<&[Action]> = at
                .iter()
                .enumerate()
                .map(|(role, action)| match action {
                    Some(Action::Loop { body, .. }) if group.contains(&role) => body.as_slice(),
                    _ => &[],
                })
                .collect();
            let before = slots.clone();
            run(&bodies, slots)?;
            if *slots != before {
                return Err(group
                    .iter()
                    .map(|&role| (role, "a loop whose iterations drift apart".to_string()))
                    .collect());
            }
            for role in group {
                pc[role] += 1;
            }
            progressed = true;
        }
        if !progressed {
            return Err(at
                .iter()
                .enumerate()
                .filter_map(|(role, action)| action.map(|a| (role, describe(a))))
                .collect());
        }
    }
}

/// Performs `action` if it does not block. Loops are left to [`lockstep_group`].
fn perform(action: &Action, slots: &mut [ChannelSlots]) -> bool {
    match *action {
        Action::Acquire(c) if slots[c].free() > 0 => slots[c].held_by_producer += 1,
        Action::Push(c) => {
            slots[c].held_by_producer -= 1;
            slots[c].filled += 1;
        }
        Action::Pop(c) if slots[c].filled > 0 => {
            slots[c].filled -= 1;
            slots[c].held_by_consumer += 1;
        }
        Action::Release(c) => slots[c].held_by_consumer -= 1,
        Action::Acquire(_) | Action::Pop(_) | Action::Loop { .. } => return false,
    }
    true
}

/// The roles that have to run their current loops together: `seed`, every role whose loop shares a
/// channel with that of `seed`, and so on. `None` if one of them is not in front of such a loop.
fn lockstep_group(at: &[Option<&Action>], seed: usize) -> Option<Vec<usize>> {
    let Some(Action::Loop { bound, .. }) = at[seed] else {
        return None;
    };
    let channels_of: Vec<Vec<usize>> = at
        .iter()
        .map(|s| match s {
            Some(Action::Loop { bound: b, body }) if b == bound => touched(body),
            _ => Vec::new(),
        })
        .collect();
    let mut group = vec![seed];
    let mut next = 0;
    while next < group.len() {
        for &c in &channels_of[group[next]] {
            let partner =
                (0..at.len()).find(|&r| r != group[next] && channels_of[r].contains(&c))?;
            if !group.contains(&partner) {
                group.push(partner);
            }
        }
        next += 1;
    }
    Some(group)
}

fn touched(body: &[Action]) -> Vec<usize> {
    body.iter()
        .flat_map(|s| match s {
            Action::Acquire(c) | Action::Push(c) | Action::Pop(c) | Action::Release(c) => vec![*c],
            Action::Loop { body, .. } => touched(body),
        })
        .collect()
}

fn describe(action: &Action) -> String {
    match action {
        Action::Acquire(c) => format!("ch_acquire (channel {c} full)"),
        Action::Pop(c) => format!("ch_pop (channel {c} empty)"),
        Action::Push(c) => format!("ch_push (channel {c})"),
        Action::Release(c) => format!("ch_release (channel {c})"),
        Action::Loop { bound, .. } => {
            format!("mkt.for {bound} (no partner loop with the same trip count)")
        }
    }
}
