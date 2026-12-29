//! The ops that order Tasks on different SMs: `mkt.events`, `mkt.event_wait` and
//! `mkt.event_signal`.

use common::TypeExt;
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::TypedHandle,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{DimEventCoord, DimTriggerCount, EventCoordAttr, TriggerCountsAttr},
    ops::coords::verify_coords,
    types::EventsType,
};

// Shared by `mkt.event_wait` and `mkt.event_signal`. The op macro would define it once per op.
pliron::dict_key!(ATTR_KEY_COORD, "coord");

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of the Event ops.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EventOpErr {
    #[error("mkt.events trigger rank ({triggers}) does not match events rank ({rank})")]
    TriggerRankMismatch { triggers: usize, rank: usize },
    #[error("{op_name} operand 0 must have type mkt.events")]
    NotAnEvent { op_name: String },
    #[error("{op_name} is missing its coordinates")]
    MissingCoord { op_name: String },
}

// =======================================================================
// EventsOp (`mkt.events`)
// =======================================================================

/// Creates a grid of Events. Each one counts signals and fires at a constant trigger count.
///
/// ```text
/// ev = mkt.events <trigger = [uniform(1), with_tail(2, 1)]> : mkt.events <[cdiv(B, 128), 3]>
/// ```
#[pliron_op(
    name = "mkt.events",
    format = "`<trigger = ` attr($triggers, $TriggerCountsAttr) `> : ` type($0)",
    attributes = (triggers: TriggerCountsAttr),
    results = (events: EventsType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
)]
#[derive(Debug)]
pub struct EventsOp;

impl EventsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `triggers` does not have one count per dimension of the grid.
    pub fn new(
        ctx: &mut Context,
        events_ty: TypedHandle<EventsType>,
        triggers: TriggerCountsAttr,
    ) -> Result<Self> {
        let rank = events_ty.deref(ctx).bounds().len();
        if triggers.triggers().len() != rank {
            return input_err_noloc!(EventOpErr::TriggerRankMismatch {
                triggers: triggers.triggers().len(),
                rank,
            });
        }
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![events_ty.into()], vec![], vec![], 0);
        let events = Self { op };
        events.set_attr_triggers(ctx, triggers);
        Ok(events)
    }

    /// The trigger counts, one entry per dimension of the grid.
    ///
    /// # Panics
    ///
    /// Panics if the op has no `triggers`, which its verifier rejects.
    pub fn triggers(&self, ctx: &Context) -> Vec<DimTriggerCount> {
        let triggers = self.get_attr_triggers(ctx);
        let triggers = triggers.expect("a verified EventsOp has triggers");
        triggers.triggers().to_vec()
    }
}

impl Verify for EventsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let events_ty = EventsType::of_value(ctx, self.get_result_events(ctx))?;
        let rank = events_ty.bounds().len();
        let triggers = self.get_attr_triggers(ctx);
        let num_triggers = triggers.as_ref().map_or(0, |t| t.triggers().len());
        if num_triggers != rank {
            return verify_err!(
                self.loc(ctx),
                EventOpErr::TriggerRankMismatch {
                    triggers: num_triggers,
                    rank,
                }
            );
        }
        triggers.map_or(Ok(()), |t| t.verify(ctx))
    }
}

// =======================================================================
// EventWaitOp (`mkt.event_wait`) and EventSignalOp (`mkt.event_signal`)
// =======================================================================

/// Implements what waiting for an Event and signalling one have in common. The operands are the
/// grid of Events, followed by coordinates.
macro_rules! impl_event_access {
    ($op:ident) => {
        impl $op {
            /// Creates the op for the Event of `events` that `coord` computes from `coords`.
            ///
            /// # Errors
            ///
            /// Returns an error if `coord` does not fit the grid of Events or the coordinates.
            pub fn new(
                ctx: &mut Context,
                events: Value,
                coords: Vec<Value>,
                coord: EventCoordAttr,
            ) -> Result<Self> {
                let operands = [events].into_iter().chain(coords).collect();
                let info = Self::get_concrete_op_info();
                let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
                op.deref_mut(ctx)
                    .attributes
                    .set(ATTR_KEY_COORD.clone(), coord);
                let this = Self { op };
                this.verify(ctx)?;
                Ok(this)
            }

            /// How to compute the Event from the coordinates.
            ///
            /// # Panics
            ///
            /// Panics if the op has no `coord`, which its verifier rejects.
            pub fn coord(&self, ctx: &Context) -> EventCoordAttr {
                let coord = self.get_attr_coord(ctx);
                coord.expect("a verified Event op has a coord")
            }

            fn get_attr_coord(&self, ctx: &Context) -> Option<EventCoordAttr> {
                let op = self.get_operation().deref(ctx);
                op.attributes.get(&ATTR_KEY_COORD).cloned()
            }

            /// The grid of Events.
            pub fn event(&self, ctx: &Context) -> Value {
                self.get_operation().deref(ctx).get_operand(0)
            }

            /// The coordinates that [`coord`](Self::coord) refers to.
            pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
                self.get_operation().deref(ctx).operands().skip(1).collect()
            }
        }

        impl Verify for $op {
            fn verify(&self, ctx: &Context) -> Result<()> {
                verify_event_access(ctx, self.get_operation(), self.get_attr_coord(ctx))
            }
        }
    };
}

/// Waits until one Event has fired.
///
/// ```text
/// mkt.event_wait (ev, i, k) <coord = [c0 / 1, c1 / 2]>    // waits for ev[i, k / 2]
/// ```
#[pliron_op(
    name = "mkt.event_wait",
    format = "`(` operands(CharSpace(`,`)) `) <coord = ` attr($coord, $EventCoordAttr) `>`",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct EventWaitOp;

impl_event_access!(EventWaitOp);

/// Adds 1 to the counter of one Event. The verifier checks that everything the role stored has
/// reached HBM before.
#[pliron_op(
    name = "mkt.event_signal",
    format = "`(` operands(CharSpace(`,`)) `) <coord = ` attr($coord, $EventCoordAttr) `>`",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct EventSignalOp;

impl_event_access!(EventSignalOp);

fn verify_event_access(
    ctx: &Context,
    op: Ptr<Operation>,
    coord: Option<EventCoordAttr>,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    let op_name = Operation::get_opid(op, ctx).to_string();
    let operands: Vec<Value> = op.deref(ctx).operands().collect();
    let Some((&events, coords)) = operands.split_first() else {
        return verify_err!(loc, EventOpErr::NotAnEvent { op_name });
    };
    let Ok(events_ty) = EventsType::of_value(ctx, events) else {
        return verify_err!(loc, EventOpErr::NotAnEvent { op_name });
    };
    let Some(coord) = coord else {
        return verify_err!(loc, EventOpErr::MissingCoord { op_name });
    };
    coord.verify(ctx)?;
    let entries = coord.entries().iter().map(|entry| match *entry {
        DimEventCoord::Div { arg_idx, .. } => Some(arg_idx),
        DimEventCoord::Zero => None,
    });
    verify_coords(ctx, op, coords, entries, events_ty.bounds().len())
}
