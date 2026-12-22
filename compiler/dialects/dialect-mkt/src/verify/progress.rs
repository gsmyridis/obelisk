//! **T3:** the roles of one Task always finish, and leave every channel empty.
//!
//! Roles only ever block on their channels, and each channel has one producer and
//! one consumer. Such a program is a Kahn process network with bounded buffers:
//! whether it finishes does not depend on how the roles are interleaved. So it is
//! enough to exhibit **one** complete schedule, and we find it by running the
//! channel operations of all roles greedily.
//!
//! Loops are handled by induction instead of unrolling, which also covers symbolic
//! trip counts. Loops that exchange pages run in lock-step: they must have equal
//! trip counts, and one iteration must leave every channel exactly as it found it.
//! Then any number of iterations does.
//!
//! Event waits are ignored here. T4 makes every Event depend only on earlier Task
//! families, which finish without help from this one.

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

use super::{MktVerifyErr, RoleView};
use crate::{
    attributes::BoundExpr,
    ops::{ChAcquireOp, ChPopOp, ChPushAsyncOp, ChPushOp, ChReleaseOp, ForOp},
};

/// One blocking or freeing action on a channel, or a loop of them.
enum Step {
    Acquire(usize),
    Push(usize),
    Pop(usize),
    Release(usize),
    Loop { bound: BoundExpr, body: Vec<Step> },
}

/// Where the `depth` slots of a channel are; the rest are free.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Slots {
    depth: u32,
    held_by_producer: u32,
    filled: u32,
    held_by_consumer: u32,
}

impl Slots {
    fn free(self) -> u32 {
        self.depth - self.held_by_producer - self.filled - self.held_by_consumer
    }

    fn is_empty(self) -> bool {
        self.free() == self.depth
    }
}

/// Checks T3 for one warp-specialized Task. `depths` maps each channel (by index)
/// to its slot count.
pub(super) fn verify_progress(
    ctx: &Context,
    roles: &[RoleView],
    depths: &[u32],
    loc: Location,
) -> Result<()> {
    let programs: Vec<Vec<Step>> = roles
        .iter()
        .map(|r| collect_steps(ctx, r.entry, &r.channels))
        .collect();
    let mut slots: Vec<Slots> = depths
        .iter()
        .map(|&depth| Slots {
            depth,
            held_by_producer: 0,
            filled: 0,
            held_by_consumer: 0,
        })
        .collect();

    let programs: Vec<&[Step]> = programs.iter().map(Vec::as_slice).collect();
    if let Err(stuck) = run(&programs, &mut slots) {
        let blocked = stuck
            .iter()
            .map(|(role, step)| format!("@{} at {step}", roles[*role].name))
            .collect::<Vec<_>>()
            .join(", ");
        return verify_err!(loc, MktVerifyErr::ChannelDeadlock { blocked });
    }
    if let Some(channel) = slots.iter().position(|s| !s.is_empty()) {
        return verify_err!(loc, MktVerifyErr::ChannelNotDrained { channel });
    }
    Ok(())
}

fn collect_steps(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    channels: &HashMap<Value, usize>,
) -> Vec<Step> {
    let mut steps = Vec::new();
    for op in block.deref(ctx).iter(ctx) {
        if let Some(o) = Operation::get_op::<ChAcquireOp>(op, ctx) {
            steps.push(Step::Acquire(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChPushOp>(op, ctx) {
            steps.push(Step::Push(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChPushAsyncOp>(op, ctx) {
            steps.push(Step::Push(channels[&o.get_operand_tx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChPopOp>(op, ctx) {
            steps.push(Step::Pop(channels[&o.get_operand_rx(ctx)]));
        } else if let Some(o) = Operation::get_op::<ChReleaseOp>(op, ctx) {
            steps.push(Step::Release(channels[&o.get_operand_rx(ctx)]));
        } else if let Some(f) = Operation::get_op::<ForOp>(op, ctx) {
            let body = collect_steps(ctx, f.get_body_block(ctx), channels);
            if !body.is_empty() {
                let bound = f
                    .get_attr_bound(ctx)
                    .expect("verified ForOp has bound")
                    .bound()
                    .clone();
                steps.push(Step::Loop { bound, body });
            }
        }
    }
    steps
}

/// The roles that could not finish, each with the step it stopped at.
type Stuck = Vec<(usize, String)>;

/// Runs one program per role until all are done, or reports where they stopped.
fn run(programs: &[&[Step]], slots: &mut Vec<Slots>) -> std::result::Result<(), Stuck> {
    let mut pc = vec![0usize; programs.len()];
    loop {
        let mut progressed = false;
        for (role, program) in programs.iter().enumerate() {
            while program.get(pc[role]).is_some_and(|s| fire(s, slots)) {
                pc[role] += 1;
                progressed = true;
            }
        }
        let at: Vec<Option<&Step>> = programs.iter().zip(&pc).map(|(p, &i)| p.get(i)).collect();
        if at.iter().all(Option::is_none) {
            return Ok(());
        }
        // Every role is done, blocked, or in front of a loop.
        if let Some(group) = (0..at.len()).find_map(|seed| lockstep_group(&at, seed)) {
            let bodies: Vec<&[Step]> = at
                .iter()
                .enumerate()
                .map(|(role, step)| match step {
                    Some(Step::Loop { body, .. }) if group.contains(&role) => body.as_slice(),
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
                .filter_map(|(role, step)| step.map(|s| (role, describe(s))))
                .collect());
        }
    }
}

/// Performs `step` if it does not block. Loops are left to [`lockstep_group`].
fn fire(step: &Step, slots: &mut [Slots]) -> bool {
    match *step {
        Step::Acquire(c) if slots[c].free() > 0 => slots[c].held_by_producer += 1,
        Step::Push(c) => {
            slots[c].held_by_producer -= 1;
            slots[c].filled += 1;
        }
        Step::Pop(c) if slots[c].filled > 0 => {
            slots[c].filled -= 1;
            slots[c].held_by_consumer += 1;
        }
        Step::Release(c) => slots[c].held_by_consumer -= 1,
        Step::Acquire(_) | Step::Pop(_) | Step::Loop { .. } => return false,
    }
    true
}

/// Starting from `seed`, gathers every role whose current loop shares a channel
/// with one already in the group. `None` if some partner is not at such a loop.
fn lockstep_group(at: &[Option<&Step>], seed: usize) -> Option<Vec<usize>> {
    let Some(Step::Loop { bound, .. }) = at[seed] else {
        return None;
    };
    let channels_of: Vec<Vec<usize>> = at
        .iter()
        .map(|s| match s {
            Some(Step::Loop { bound: b, body }) if b == bound => touched(body),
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

fn touched(body: &[Step]) -> Vec<usize> {
    body.iter()
        .flat_map(|s| match s {
            Step::Acquire(c) | Step::Push(c) | Step::Pop(c) | Step::Release(c) => vec![*c],
            Step::Loop { body, .. } => touched(body),
        })
        .collect()
}

fn describe(step: &Step) -> String {
    match step {
        Step::Acquire(c) => format!("ch_acquire (channel {c} full)"),
        Step::Pop(c) => format!("ch_pop (channel {c} empty)"),
        Step::Push(c) => format!("ch_push (channel {c})"),
        Step::Release(c) => format!("ch_release (channel {c})"),
        Step::Loop { bound, .. } => {
            format!("mkt.for {bound} (no partner loop with the same trip count)")
        }
    }
}
