//! **T4:** every HBM read sees finished data, and every Event fires.
//!
//! The proof has four parts, checked for all values of the symbolic sizes:
//!
//! 1. **One writer.** A buffer is written by one store in one Task family, and the
//!    family's tiles partition it exactly: no overlap, no hole.
//! 2. **Events fire.** An Event has one signal. Its bounds and trigger counts are
//!    the ones the producer's grid implies. Its producer comes earlier in program
//!    order than every waiter; each SM runs families in that order, so the earliest
//!    unfinished family never waits on an unfinished one.
//! 3. **Updates are private.** A buffer updated in place, such as a KV cache, is a graph
//!    input that one Task family touches through one operand, and the family's tiles are
//!    disjoint. No Event orders its accesses, so nothing else may read or write it.
//! 4. **Waits cover loads.** The Event instance a load waits for is triggered only
//!    after every producer tile the load touches has reached memory.

use std::collections::{HashMap, HashSet};

use common::Dim;
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    location::Location,
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};

use super::{MktVerifyErr, op_id_string};
use crate::{
    attributes::{BoundExpr, DimTriggerCount, EventCoordEntry, TileOffsetAttr, TileOffsetEntry},
    ops::{
        EventSignalOp, EventWaitOp, EventsOp, ForOp, HbmAccess, HbmAccessKind, LoadAsyncOp,
        LoadTileOp, StoreAsyncOp, StoreTileOp, StructuredTaskOpInterface, TaskDim, WaitOp,
    },
    types::{EventsType, GBufferType},
};
use common::TypeExt;

// =======================================================================
// What each Task family does to HBM
// =======================================================================

/// The value an `mkt.coord` stands for. Two coordinates are the same iff equal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Coord {
    Grid { dim: usize, bound: BoundExpr },
    Step { of: Value, bound: BoundExpr },
}

impl Coord {
    fn bound(&self) -> &BoundExpr {
        match self {
            Self::Grid { bound, .. } | Self::Step { bound, .. } => bound,
        }
    }

    fn is_always_zero(&self) -> bool {
        *self.bound() == BoundExpr::Static(1)
    }
}

/// The part of one buffer dimension that a tile covers.
#[derive(Clone)]
enum DimBox {
    /// The single index 0.
    First,
    /// Every index.
    Whole,
    /// `[c * t, c * t + t)`.
    Tile(Coord, i64),
}

/// A box of one buffer.
struct TileAccess {
    gbuf: Value,
    dims: Vec<DimBox>,
    loc: Location,
}

/// One instance of an Event family. Per dimension: `Some((c, q))` is `c / q`,
/// `None` is 0.
#[derive(Clone)]
struct EventAccess {
    event: Value,
    dims: Vec<Option<(Coord, i64)>>,
    loc: Location,
}

struct Load {
    tile: TileAccess,
    /// Waits that always run before this load.
    after: Vec<EventAccess>,
}

struct Signal {
    at: EventAccess,
    /// Buffers whose store has completed in the signalling role.
    after_stores: Vec<Value>,
}

/// Everything one Task family does to HBM buffers and Events.
#[derive(Default)]
pub(super) struct TaskAccesses {
    grid: Vec<BoundExpr>,
    loads: Vec<Load>,
    stores: Vec<TileAccess>,
    /// Boxes that are read and overwritten in place.
    updates: Vec<TileAccess>,
    waits: Vec<EventAccess>,
    signals: Vec<Signal>,
}

/// Maps the values visible inside a role (or an unspecialized Task body) to
/// graph-level buffers / Events and to coordinates.
#[derive(Clone, Default)]
pub(super) struct Scope {
    pub graph_vals: HashMap<Value, Value>,
    pub coords: HashMap<Value, Coord>,
}

impl TaskAccesses {
    pub(super) fn new(grid: Vec<BoundExpr>) -> Self {
        Self {
            grid,
            ..Self::default()
        }
    }

    /// Records what one sequential body (a role, or a whole unspecialized Task) does.
    pub(super) fn collect(
        &mut self,
        ctx: &Context,
        body: Ptr<BasicBlock>,
        mut scope: Scope,
    ) -> Result<()> {
        let mut seq = SequentialState::default();
        self.walk(ctx, body, &mut scope, &mut seq, false)
    }

    fn walk(
        &mut self,
        ctx: &Context,
        block: Ptr<BasicBlock>,
        scope: &mut Scope,
        seq: &mut SequentialState,
        in_loop: bool,
    ) -> Result<()> {
        let outer_waits = seq.waits.len();
        let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
        for op in ops {
            let loc = op.deref(ctx).loc().clone();
            let repeated = |ctx| {
                verify_err!(
                    loc.clone(),
                    MktVerifyErr::RepeatedHbmWrite {
                        op_name: op_id_string(ctx, op)
                    }
                )
            };
            if let Some(f) = Operation::get_op::<ForOp>(op, ctx) {
                let step = f.step_coord(ctx);
                let bound = f
                    .get_attr_bound(ctx)
                    .expect("verified ForOp has bound")
                    .bound()
                    .clone();
                scope.coords.insert(step, Coord::Step { of: step, bound });
                self.walk(ctx, f.get_body_block(ctx), scope, seq, true)?;
            } else if let Some(w) = Operation::get_op::<EventWaitOp>(op, ctx) {
                let at = scope.event(
                    w.event(ctx),
                    &w.coord_operands(ctx),
                    w.get_attr_coord(ctx)
                        .expect("verified EventWaitOp")
                        .entries(),
                    loc,
                );
                seq.waits.push(at.clone());
                self.waits.push(at);
            } else if let Some(s) = Operation::get_op::<EventSignalOp>(op, ctx) {
                if in_loop {
                    return repeated(ctx);
                }
                if !seq.pending_stores.is_empty() {
                    return verify_err!(loc, MktVerifyErr::SignalBeforeStoreComplete);
                }
                seq.signalled = true;
                let at = scope.event(
                    s.event(ctx),
                    &s.coord_operands(ctx),
                    s.get_attr_coord(ctx)
                        .expect("verified EventSignalOp")
                        .entries(),
                    loc,
                );
                self.signals.push(Signal {
                    at,
                    after_stores: seq.done_stores.clone(),
                });
            } else if let Some(l) = Operation::get_op::<LoadTileOp>(op, ctx) {
                let offset = l.get_attr_offset(ctx);
                let tile = scope.tile(l.gbuf(ctx), &l.coord_operands(ctx), offset, loc);
                let after = seq.waits.clone();
                self.loads.push(Load { tile, after });
            } else if let Some(l) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
                let offset = l.get_attr_offset(ctx);
                let tile = scope.tile(l.gbuf(ctx), &l.coord_operands(ctx), offset, loc);
                let after = seq.waits.clone();
                self.loads.push(Load { tile, after });
            } else if let Some(s) = Operation::get_op::<StoreTileOp>(op, ctx) {
                if in_loop {
                    return repeated(ctx);
                }
                let offset = s.get_attr_offset(ctx);
                let tile = scope.tile(s.gbuf(ctx), &s.coord_operands(ctx), offset, loc);
                self.record_store(tile, seq)?;
                let gbuf = self.stores.last().expect("just pushed").gbuf;
                seq.done_stores.push(gbuf);
            } else if let Some(s) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
                if in_loop {
                    return repeated(ctx);
                }
                let offset = s.get_attr_offset(ctx);
                let tile = scope.tile(s.gbuf(ctx), &s.coord_operands(ctx), offset, loc);
                self.record_store(tile, seq)?;
                let gbuf = self.stores.last().expect("just pushed").gbuf;
                seq.pending_stores.insert(s.get_result_token(ctx), gbuf);
            } else if let Some(w) = Operation::get_op::<WaitOp>(op, ctx)
                && let Some(gbuf) = seq.pending_stores.remove(&w.token(ctx))
            {
                seq.done_stores.push(gbuf);
            } else if let Some(structured) =
                op_cast::<dyn StructuredTaskOpInterface>(&*Operation::get_op_dyn(op, ctx))
            {
                if in_loop {
                    return repeated(ctx);
                }
                for access in structured.hbm_accesses(ctx) {
                    let tile = scope.structured_tile(&access, loc.clone());
                    match access.kind {
                        HbmAccessKind::Load => self.loads.push(Load {
                            tile,
                            after: seq.waits.clone(),
                        }),
                        HbmAccessKind::Store => {
                            let gbuf = tile.gbuf;
                            self.record_store(tile, seq)?;
                            seq.done_stores.push(gbuf);
                        }
                        HbmAccessKind::Update => self.updates.push(tile),
                    }
                }
            }
        }
        // A wait inside a loop body only orders the rest of that iteration.
        seq.waits.truncate(outer_waits);
        Ok(())
    }

    fn record_store(&mut self, tile: TileAccess, seq: &SequentialState) -> Result<()> {
        if seq.signalled {
            return verify_err!(tile.loc, MktVerifyErr::SignalBeforeStoreComplete);
        }
        self.stores.push(tile);
        Ok(())
    }
}

/// Ordering facts at the current point of one sequential body.
#[derive(Default)]
struct SequentialState {
    waits: Vec<EventAccess>,
    pending_stores: HashMap<Value, Value>,
    done_stores: Vec<Value>,
    signalled: bool,
}

impl Scope {
    fn tile(
        &self,
        gbuf: Value,
        coords: &[Value],
        offset: Option<TileOffsetAttr>,
        loc: Location,
    ) -> TileAccess {
        let offset = offset.expect("verified transfer has an offset");
        let dims = offset
            .entries()
            .iter()
            .map(|e| match *e {
                TileOffsetEntry::Zero => DimBox::First,
                TileOffsetEntry::Scaled { arg_idx, stride } => {
                    DimBox::Tile(self.coords[&coords[arg_idx]].clone(), stride)
                }
            })
            .collect();
        TileAccess {
            gbuf: self.graph_vals[&gbuf],
            dims,
            loc,
        }
    }

    fn structured_tile(&self, access: &HbmAccess, loc: Location) -> TileAccess {
        let dims = access
            .dims
            .iter()
            .map(|d| match *d {
                TaskDim::Whole => DimBox::Whole,
                TaskDim::Tile { coord, size } => DimBox::Tile(self.coords[&coord].clone(), size),
            })
            .collect();
        TileAccess {
            gbuf: self.graph_vals[&access.gbuf],
            dims,
            loc,
        }
    }

    fn event(
        &self,
        event: Value,
        coords: &[Value],
        entries: &[EventCoordEntry],
        loc: Location,
    ) -> EventAccess {
        let dims = entries
            .iter()
            .map(|e| match *e {
                EventCoordEntry::Zero => None,
                EventCoordEntry::Div { arg_idx, divisor } => {
                    Some((self.coords[&coords[arg_idx]].clone(), divisor))
                }
            })
            .collect();
        EventAccess {
            event: self.graph_vals[&event],
            dims,
            loc,
        }
    }
}

// =======================================================================
// Cross-Task checks
// =======================================================================

/// Checks T4 over all Task families, given in program order.
pub(super) fn verify_hbm(
    ctx: &Context,
    events: &[EventsOp],
    allocas: &HashSet<Value>,
    tasks: &[TaskAccesses],
) -> Result<()> {
    let mut writers: HashMap<Value, (usize, &TileAccess)> = HashMap::new();
    for (idx, task) in tasks.iter().enumerate() {
        for store in &task.stores {
            if writers.insert(store.gbuf, (idx, store)).is_some() {
                return verify_err!(store.loc.clone(), MktVerifyErr::MultipleWriters);
            }
            verify_store_partitions_buffer(ctx, store, &task.grid)?;
        }
    }
    verify_updates(ctx, allocas, tasks)?;

    let mut signals: HashMap<Value, (usize, &Signal)> = HashMap::new();
    for (idx, task) in tasks.iter().enumerate() {
        for sig in &task.signals {
            if signals.insert(sig.at.event, (idx, sig)).is_some() {
                return verify_err!(sig.at.loc.clone(), MktVerifyErr::MultipleSignalers);
            }
        }
    }
    for ev in events {
        let Some(&(producer, sig)) = signals.get(&ev.get_result_events(ctx)) else {
            return verify_err!(ev.loc(ctx), MktVerifyErr::EventWithoutSignaler);
        };
        verify_event_fires(ctx, *ev, sig, &tasks[producer].grid)?;
    }

    for (idx, task) in tasks.iter().enumerate() {
        for wait in &task.waits {
            if signals[&wait.event].0 >= idx {
                return verify_err!(wait.loc.clone(), MktVerifyErr::WaitBeforeProducer);
            }
            verify_wait_in_bounds(ctx, wait)?;
        }
        for load in &task.loads {
            let gbuf = load.tile.gbuf;
            match writers.get(&gbuf) {
                None if allocas.contains(&gbuf) => {
                    return verify_err!(load.tile.loc.clone(), MktVerifyErr::ReadOfUnwrittenBuffer);
                }
                None => {}
                Some(&(writer, _)) if writer == idx => {
                    return verify_err!(load.tile.loc.clone(), MktVerifyErr::TaskReadsOwnOutput);
                }
                Some(&(writer, store)) => {
                    let covered = load.after.iter().any(|wait| {
                        let (producer, sig) = signals[&wait.event];
                        producer == writer
                            && sig.after_stores.contains(&gbuf)
                            && wait_covers_load(ctx, store, sig, wait, &load.tile)
                    });
                    if !covered {
                        return verify_err!(load.tile.loc.clone(), MktVerifyErr::LoadNotCovered);
                    }
                }
            }
        }
    }
    Ok(())
}

/// No Event orders accesses to an updated buffer, so its Task family must be the only one that
/// touches it, through one operand, with tiles that do not overlap.
fn verify_updates(ctx: &Context, allocas: &HashSet<Value>, tasks: &[TaskAccesses]) -> Result<()> {
    let mut touched: HashMap<Value, usize> = HashMap::new();
    for task in tasks {
        let loads = task.loads.iter().map(|l| &l.tile);
        for tile in loads.chain(&task.stores).chain(&task.updates) {
            *touched.entry(tile.gbuf).or_default() += 1;
        }
    }
    for task in tasks {
        for update in &task.updates {
            if allocas.contains(&update.gbuf) || touched[&update.gbuf] != 1 {
                return verify_err!(update.loc.clone(), MktVerifyErr::UpdatedBufferIsShared);
            }
            verify_store_partitions_buffer(ctx, update, &task.grid)?;
        }
    }
    Ok(())
}

/// The store's tiles must hit every element of the buffer exactly once.
fn verify_store_partitions_buffer(
    ctx: &Context,
    store: &TileAccess,
    grid: &[BoundExpr],
) -> Result<()> {
    let shape = GBufferType::of_value(ctx, store.gbuf)?.shape().to_vec();
    let mut used = vec![false; grid.len()];
    for (access, extent) in store.dims.iter().zip(&shape) {
        let partitions = match access {
            DimBox::First => *extent == Dim::Static(1),
            DimBox::Whole => true,
            DimBox::Tile(Coord::Grid { dim, bound }, tile) => {
                !std::mem::replace(&mut used[*dim], true) && *bound == cdiv_dim(extent, *tile)
            }
            DimBox::Tile(Coord::Step { .. }, _) => false,
        };
        if !partitions {
            return verify_err!(store.loc.clone(), MktVerifyErr::StoreNotAPartition);
        }
    }
    // Tasks that differ only in an unused coordinate would write the same tile.
    let writes_twice = grid
        .iter()
        .zip(used)
        .any(|(b, used)| !used && *b != BoundExpr::Static(1));
    if writes_twice {
        return verify_err!(store.loc.clone(), MktVerifyErr::StoreNotAPartition);
    }
    Ok(())
}

/// Every instance the Event type declares must be triggered, exactly as often as
/// its counter expects.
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
                    return verify_err!(loc, MktVerifyErr::EventBoundsMismatch);
                }
                bounds.push(cdiv_bound(bound, *q));
                computed.push(Some(dim_trigger(bound, *q as u64, loc.clone())?));
            }
            Some((Coord::Step { .. }, _)) => {
                return verify_err!(loc, MktVerifyErr::EventBoundsMismatch);
            }
        }
    }
    if EventsType::of_value(ctx, sig.at.event)?.bounds() != bounds {
        return verify_err!(loc, MktVerifyErr::EventBoundsMismatch);
    }

    // Grid coordinates the signal ignores all land on the same instance.
    let mut collapsed: u64 = 1;
    for (bound, used) in grid.iter().zip(used) {
        match bound {
            _ if used => {}
            BoundExpr::Static(n) => collapsed *= *n as u64,
            BoundExpr::CdivSym { .. } => {
                return verify_err!(loc, MktVerifyErr::SymbolicUnreferencedGridDim);
            }
        }
    }

    let declared = ev
        .get_attr_triggers(ctx)
        .expect("verified EventsOp has triggers")
        .triggers()
        .to_vec();
    // `None` dimensions share `collapsed`; how they factor it does not matter.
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
            MktVerifyErr::EventTriggerMismatch { declared, computed }
        );
    }
    Ok(())
}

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
        BoundExpr::CdivSym { .. } => {
            verify_err!(loc, MktVerifyErr::SymbolicNonUnitTrigger { divisor })
        }
    }
}

/// A wait past the last instance would poll a counter nobody increments.
fn verify_wait_in_bounds(ctx: &Context, wait: &EventAccess) -> Result<()> {
    let bounds = EventsType::of_value(ctx, wait.event)?.bounds().to_vec();
    let in_bounds = wait.dims.iter().zip(&bounds).all(|(access, bound)| {
        let Some((coord, q)) = access else {
            return true;
        };
        match (cdiv_bound(coord.bound(), *q), bound) {
            (BoundExpr::Static(n), BoundExpr::Static(limit)) => n <= *limit,
            // Symbols are only known to be >= 1.
            (BoundExpr::Static(n), BoundExpr::CdivSym { .. }) => n == 1,
            (a, b) => a == *b,
        }
    });
    if !in_bounds {
        return verify_err!(wait.loc.clone(), MktVerifyErr::WaitOutOfBounds);
    }
    Ok(())
}

/// Whether every producer tile that `load` touches has been stored once the
/// instance named by `wait` is complete.
///
/// Along one buffer dimension, let the producer store tiles of `s` and signal
/// instance `p / q`. Instance `e` then completes the range `[e*q*s, (e+1)*q*s)`.
/// A load of tile `t` at `c*t` that waits for `c / r` stays inside that range for
/// every `c` when `r*t == q*s`.
fn wait_covers_load(
    ctx: &Context,
    store: &TileAccess,
    sig: &Signal,
    wait: &EventAccess,
    load: &TileAccess,
) -> bool {
    let ev_ty = EventsType::of_value(ctx, wait.event).expect("verified event value");
    store.dims.iter().zip(&load.dims).all(|(stored, loaded)| {
        let DimBox::Tile(Coord::Grid { dim, .. }, store_tile) = stored else {
            return true;
        };
        let signalled = sig.at.dims.iter().enumerate().find_map(|(j, d)| match d {
            Some((Coord::Grid { dim: d, .. }, q)) if d == dim => Some((j, *q)),
            _ => None,
        });
        // The signal ignores this coordinate: an instance completes the whole dimension.
        let Some((j, q)) = signalled else {
            return true;
        };
        if ev_ty.bounds()[j] == BoundExpr::Static(1) {
            return true;
        }
        let span = i128::from(q) * i128::from(*store_tile);
        match (loaded, &wait.dims[j]) {
            // One instance out of several never covers the whole dimension.
            (DimBox::Whole, _) => false,
            (DimBox::First, None) => true,
            (DimBox::First, Some((c, _))) => c.is_always_zero(),
            (DimBox::Tile(c, tile), None) => c.is_always_zero() && i128::from(*tile) <= span,
            (DimBox::Tile(c, tile), Some((w, r))) => {
                c == w && i128::from(*r) * i128::from(*tile) == span
            }
        }
    })
}

fn cdiv_dim(extent: &Dim, tile: i64) -> BoundExpr {
    match extent {
        Dim::Static(n) => BoundExpr::Static(cdiv(*n, tile)),
        Dim::Symbolic(sym) => BoundExpr::CdivSym {
            sym: sym.clone(),
            tile,
        },
    }
}

/// `ceil(ceil(x / t) / q) == ceil(x / (t * q))`.
fn cdiv_bound(bound: &BoundExpr, q: i64) -> BoundExpr {
    match bound {
        BoundExpr::Static(n) => BoundExpr::Static(cdiv(*n, q)),
        BoundExpr::CdivSym { sym, tile } => BoundExpr::CdivSym {
            sym: sym.clone(),
            tile: tile.saturating_mul(q),
        },
    }
}

fn cdiv(n: i64, d: i64) -> i64 {
    n / d + i64::from(n % d != 0)
}
