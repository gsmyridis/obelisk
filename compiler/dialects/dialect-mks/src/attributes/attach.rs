//! Reading and writing the schedule of an op.
//!
//! The schedule is an extra entry in the attribute dictionary of an `mkf.kernel` or a structured
//! op, so `mkf` and `mkg` do not know that schedules exist.

use pliron::{
    context::{Context, Ptr},
    operation::Operation,
};

use super::ScheduleAttr;

pliron::dict_key!(
    /// The attribute dictionary entry that holds an op's [`ScheduleAttr`].
    ATTR_KEY_SCHEDULE,
    "schedule"
);

/// The schedule attached to `op`, if it has one.
pub fn op_schedule(ctx: &Context, op: Ptr<Operation>) -> Option<ScheduleAttr> {
    op.deref(ctx)
        .attributes
        .get::<ScheduleAttr>(&ATTR_KEY_SCHEDULE)
        .cloned()
}

/// Attaches `schedule` to `op`, replacing the one it had.
pub fn set_op_schedule(ctx: &mut Context, op: Ptr<Operation>, schedule: ScheduleAttr) {
    op.deref_mut(ctx)
        .attributes
        .set(ATTR_KEY_SCHEDULE.clone(), schedule);
}

/// Detaches the schedule of `op`, if it has one.
pub fn remove_op_schedule(ctx: &mut Context, op: Ptr<Operation>) {
    op.deref_mut(ctx).attributes.0.remove(&ATTR_KEY_SCHEDULE);
}
