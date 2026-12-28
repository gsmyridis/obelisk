//! **T4:** every read of HBM sees finished data, and every Event fires.
//!
//! The proof has four parts. Each holds for all values of the symbolic sizes.
//!
//! 1. **One writer.** The caller fills the inputs of the graph, and no Task stores to them. One store
//!    in one `mkt.tasks` writes any other buffer that is read or is an output, and the tiles that its
//!    Tasks store cover the buffer exactly once.
//! 2. **Events fire.** One `mkt.event_signal` signals the Events of an `mkt.events`. The number of
//!    Events and their trigger counts are what the grid of the signalling Tasks implies. Those
//!    Tasks come earlier in program order than every Task that waits. Since each SM runs its Tasks
//!    in that order, the earliest `mkt.tasks` that is not finished never waits for an unfinished
//!    one.
//! 3. **Updates are private.** A buffer that is updated in place, such as a KV cache, is an input,
//!    because an update keeps most of what was there before. One `mkt.tasks` touches it through one operand, and its tiles are disjoint. No Event
//!    orders these accesses, so nothing else may read or write the buffer.
//! 4. **Waits cover loads.** Before a load there is a wait for an Event that fires only after every
//!    tile that the load touches has reached HBM.

use std::collections::{HashMap, HashSet};

use common::{Dim, TypeExt};
use dialect_mks::DimTriggerCount;
use pliron::{
    context::Context, location::Location, op::Op, result::Result, value::Value, verify_err,
};

use super::{
    GraphVerifyErr,
    accesses::{Coord, DimBox, EventAccess, Signal, TaskAccesses, TileAccess},
};
use crate::{
    attributes::BoundExpr,
    ops::{EventsOp, GraphOp},
    types::{EventsType, HbmBufferType},
};

/// Checks T4. `tasks` are the accesses of every `mkt.tasks` in program order, `events` every
/// `mkt.events` of `graph`.
pub(super) fn verify_hbm(
    ctx: &Context,
    graph: GraphOp,
    events: &[EventsOp],
    tasks: &[TaskAccesses],
) -> Result<()> {
    let inputs: HashSet<Value> = graph.inputs(ctx).into_iter().collect();
    let mut writers: HashMap<Value, (usize, &TileAccess)> = HashMap::new();
    for (idx, task) in tasks.iter().enumerate() {
        for store in &task.stores {
            if inputs.contains(&store.buffer) {
                return verify_err!(store.loc.clone(), GraphVerifyErr::StoreToInput);
            }
            if writers.insert(store.buffer, (idx, store)).is_some() {
                return verify_err!(store.loc.clone(), GraphVerifyErr::MultipleWriters);
            }
            verify_tiles_disjoint(ctx, store, &task.grid, Coverage::Whole)?;
        }
    }
    verify_updates(ctx, &inputs, tasks)?;
    let mut outputs = graph.outputs(ctx).into_iter();
    if let Some(index) = outputs.position(|output| !writers.contains_key(&output)) {
        return verify_err!(graph.loc(ctx), GraphVerifyErr::UnwrittenOutput { index });
    }

    let mut signals: HashMap<Value, (usize, &Signal)> = HashMap::new();
    for (idx, task) in tasks.iter().enumerate() {
        for sig in &task.signals {
            if signals.insert(sig.at.events, (idx, sig)).is_some() {
                return verify_err!(sig.at.loc.clone(), GraphVerifyErr::MultipleSignalers);
            }
        }
    }
    for ev in events {
        let Some(&(producer, sig)) = signals.get(&ev.get_result_events(ctx)) else {
            return verify_err!(ev.loc(ctx), GraphVerifyErr::EventWithoutSignaler);
        };
        verify_event_fires(ctx, *ev, sig, &tasks[producer].grid)?;
    }

    for (idx, task) in tasks.iter().enumerate() {
        for wait in &task.waits {
            if signals[&wait.events].0 >= idx {
                return verify_err!(wait.loc.clone(), GraphVerifyErr::WaitBeforeProducer);
            }
            verify_wait_in_bounds(ctx, wait)?;
        }
        for load in &task.loads {
            let buffer = load.tile.buffer;
            match writers.get(&buffer) {
                None if !inputs.contains(&buffer) => {
                    return verify_err!(
                        load.tile.loc.clone(),
                        GraphVerifyErr::ReadOfUnwrittenBuffer
                    );
                }
                None => {}
                Some(&(writer, _)) if writer == idx => {
                    return verify_err!(load.tile.loc.clone(), GraphVerifyErr::TaskReadsOwnOutput);
                }
                Some(&(writer, store)) => {
                    let covered = load.earlier_waits.iter().any(|wait| {
                        let (producer, sig) = signals[&wait.events];
                        producer == writer
                            && sig.stored_buffers.contains(&buffer)
                            && wait_covers_load(ctx, store, sig, wait, &load.tile)
                    });
                    if !covered {
                        return verify_err!(load.tile.loc.clone(), GraphVerifyErr::LoadNotCovered);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Checks that a buffer that is updated in place is an input and is touched by one `mkt.tasks` only, through one
/// operand, with tiles that do not overlap. No Event orders accesses to it.
fn verify_updates(ctx: &Context, inputs: &HashSet<Value>, tasks: &[TaskAccesses]) -> Result<()> {
    let mut touched: HashMap<Value, usize> = HashMap::new();
    for task in tasks {
        let loads = task.loads.iter().map(|l| &l.tile);
        for tile in loads.chain(&task.stores).chain(&task.updates) {
            *touched.entry(tile.buffer).or_default() += 1;
        }
    }
    for task in tasks {
        for update in &task.updates {
            if !inputs.contains(&update.buffer) || touched[&update.buffer] != 1 {
                return verify_err!(update.loc.clone(), GraphVerifyErr::UpdatedBufferIsShared);
            }
            verify_tiles_disjoint(ctx, update, &task.grid, Coverage::Some)?;
        }
    }
    Ok(())
}

/// How much of a buffer the tiles of all Tasks have to cover.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Coverage {
    Whole,
    /// Any part. Enough for an update, which leaves the rest of the buffer as it was.
    Some,
}

/// Checks that no element of the buffer is in the tiles of two Tasks and that the tiles have the
/// `coverage`.
fn verify_tiles_disjoint(
    ctx: &Context,
    store: &TileAccess,
    grid: &[BoundExpr],
    coverage: Coverage,
) -> Result<()> {
    let shape = HbmBufferType::of_value(ctx, store.buffer)?.shape().to_vec();
    let mut used = vec![false; grid.len()];
    for (access, extent) in store.dims.iter().zip(&shape) {
        let partitions = match access {
            DimBox::First => *extent == Dim::Static(1),
            DimBox::Whole => true,
            DimBox::Tile(Coord::Grid { dim, bound }, tile) => {
                !std::mem::replace(&mut used[*dim], true)
                    && *bound == BoundExpr::tiles_in(extent, *tile)
            }
            DimBox::Slice(Coord::Grid { dim, .. }) => {
                !std::mem::replace(&mut used[*dim], true) && coverage == Coverage::Some
            }
            DimBox::Tile(Coord::Step { .. }, _) | DimBox::Slice(Coord::Step { .. }) => false,
        };
        if !partitions {
            return verify_err!(store.loc.clone(), GraphVerifyErr::StoreNotAPartition);
        }
    }
    // Tasks that differ only in an unused coordinate write the same tile.
    let writes_twice = grid
        .iter()
        .zip(used)
        .any(|(b, used)| !used && *b != BoundExpr::Static(1));
    if writes_twice {
        return verify_err!(store.loc.clone(), GraphVerifyErr::StoreNotAPartition);
    }
    Ok(())
}

/// Checks that every Event of `ev` gets exactly as many signals as its trigger count says, if the
/// Tasks of `grid` signal `sig`.
fn verify_event_fires(ctx: &Context, ev: EventsOp, sig: &Signal, grid: &[BoundExpr]) -> Result<()> {
    let loc = sig.at.loc.clone();
    let mut used = vec![false; grid.len()];
    let mut bounds = Vec::with_capacity(sig.at.dims.len());
    let mut computed: Vec<Option<DimTriggerCount>> = Vec::with_capacity(sig.at.dims.len());
    for access in &sig.at.dims {
        match access {
            None => {
                bounds.push(BoundExpr::Static(1));
                computed.push(None);
            }
            Some((Coord::Grid { dim, bound }, q)) => {
                if std::mem::replace(&mut used[*dim], true) {
                    return verify_err!(loc, GraphVerifyErr::EventBoundsMismatch);
                }
                bounds.push(bound.ceil_div(*q));
                computed.push(Some(dim_trigger(bound, *q as u64, loc.clone())?));
            }
            Some((Coord::Step { .. }, _)) => {
                return verify_err!(loc, GraphVerifyErr::EventBoundsMismatch);
            }
        }
    }
    if EventsType::of_value(ctx, sig.at.events)?.bounds() != bounds {
        return verify_err!(loc, GraphVerifyErr::EventBoundsMismatch);
    }

    // Tasks that differ only in a coordinate that the signal ignores signal the same Event.
    let mut collapsed: u64 = 1;
    for (bound, used) in grid.iter().zip(used) {
        match bound {
            _ if used => {}
            BoundExpr::Static(n) => match collapsed.checked_mul(*n as u64) {
                Some(product) => collapsed = product,
                None => return verify_err!(loc, GraphVerifyErr::TooManySignals),
            },
            BoundExpr::CeilDiv { .. } => {
                return verify_err!(loc, GraphVerifyErr::SymbolicUnreferencedGridDim);
            }
        }
    }

    let declared = ev
        .get_attr_triggers(ctx)
        .expect("verified EventsOp has triggers")
        .triggers()
        .to_vec();
    // The dimensions without a coordinate have one Event, which counts all `collapsed` Tasks. How
    // the declared counts of these dimensions factor that number does not matter.
    let mut declared_collapsed: Option<u64> = Some(1);
    let mut matches = declared.len() == computed.len();
    for (d, c) in declared.iter().zip(&computed) {
        match (d, c) {
            (_, Some(c)) => matches &= d == c,
            (DimTriggerCount::Uniform(n), None) => {
                declared_collapsed = declared_collapsed.and_then(|p| p.checked_mul(*n));
            }
            (DimTriggerCount::WithTail { .. }, None) => matches = false,
        }
    }
    if !matches || declared_collapsed != Some(collapsed) {
        let mut rest = collapsed;
        let computed = computed
            .into_iter()
            .map(|t| t.unwrap_or_else(|| DimTriggerCount::Uniform(std::mem::replace(&mut rest, 1))))
            .collect();
        return verify_err!(
            ev.loc(ctx),
            GraphVerifyErr::EventTriggerMismatch { declared, computed }
        );
    }
    Ok(())
}

/// The trigger counts along one dimension if `divisor` Tasks in a row share an Event.
fn dim_trigger(bound: &BoundExpr, divisor: u64, loc: Location) -> Result<DimTriggerCount> {
    if divisor == 1 {
        return Ok(DimTriggerCount::Uniform(1));
    }
    match bound {
        BoundExpr::Static(n) => {
            let n = *n as u64;
            Ok(match n % divisor {
                0 => DimTriggerCount::Uniform(divisor),
                _ if n < divisor => DimTriggerCount::Uniform(n),
                tail => DimTriggerCount::WithTail {
                    interior: divisor,
                    tail,
                },
            })
        }
        BoundExpr::CeilDiv { .. } => {
            verify_err!(loc, GraphVerifyErr::SymbolicNonUnitTrigger { divisor })
        }
    }
}

/// Checks that `wait` never names an Event past the end of the grid, which would never fire.
fn verify_wait_in_bounds(ctx: &Context, wait: &EventAccess) -> Result<()> {
    let bounds = EventsType::of_value(ctx, wait.events)?.bounds().to_vec();
    let in_bounds = wait.dims.iter().zip(&bounds).all(|(access, bound)| {
        let Some((coord, q)) = access else {
            return true;
        };
        match (coord.bound().ceil_div(*q), bound) {
            (BoundExpr::Static(n), BoundExpr::Static(limit)) => n <= *limit,
            // All that is known about a symbol is that it is at least 1.
            (BoundExpr::Static(n), BoundExpr::CeilDiv { .. }) => n == 1,
            (a, b) => a == *b,
        }
    });
    if !in_bounds {
        return verify_err!(wait.loc.clone(), GraphVerifyErr::WaitOutOfBounds);
    }
    Ok(())
}

/// Whether every tile of `store` that `load` touches has been stored once the Event of `wait` has
/// fired.
///
/// Take one buffer dimension. Let the producer at coordinate `p` store a tile of `s` elements and
/// signal Event `p / q`. When Event `e` fires, the elements `[e*q*s, (e+1)*q*s)` are stored. A load
/// of the `t` elements at `c*t` that waits for Event `c / r` stays inside of that range for every
/// `c` if `r*t == q*s`.
fn wait_covers_load(
    ctx: &Context,
    store: &TileAccess,
    sig: &Signal,
    wait: &EventAccess,
    load: &TileAccess,
) -> bool {
    let ev_ty = EventsType::of_value(ctx, wait.events).expect("verified event value");
    store.dims.iter().zip(&load.dims).all(|(stored, loaded)| {
        let DimBox::Tile(Coord::Grid { dim, .. }, store_tile) = stored else {
            return true;
        };
        let signalled = sig.at.dims.iter().enumerate().find_map(|(j, d)| match d {
            Some((Coord::Grid { dim: d, .. }, q)) if d == dim => Some((j, *q)),
            _ => None,
        });
        // If the signal ignores this coordinate, each Event stands for the whole dimension.
        let Some((j, q)) = signalled else {
            return true;
        };
        if ev_ty.bounds()[j] == BoundExpr::Static(1) {
            return true;
        }
        let span = i128::from(q) * i128::from(*store_tile);
        match (loaded, &wait.dims[j]) {
            // One Event out of several never stands for the whole dimension.
            (DimBox::Whole | DimBox::Slice(_), _) => false,
            (DimBox::First, None) => true,
            (DimBox::First, Some((c, _))) => c.is_always_zero(),
            (DimBox::Tile(c, tile), None) => c.is_always_zero() && i128::from(*tile) <= span,
            (DimBox::Tile(c, tile), Some((w, r))) => {
                c == w && i128::from(*r) * i128::from(*tile) == span
            }
        }
    })
}
