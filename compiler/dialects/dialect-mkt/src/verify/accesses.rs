//! Collects what the Tasks of each `mkt.tasks` do to HBM buffers and Events, for the T4 check in
//! [`super::hbm`].
//!
//! Every access is expressed in graph-level buffers and Events and in [`Coord`]s, so that accesses
//! from different Tasks and roles can be compared. Each sequential body is walked once, in order,
//! to record which waits come before a load and which stores have completed before a signal.

use std::collections::{HashMap, HashSet};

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

use super::{GraphVerifyErr, op_id_string};
use crate::{
    attributes::{BoundExpr, DimEventCoord, DimTileOffset, EventCoordAttr, TileOffsetAttr},
    ops::{
        DimFootprint, EventSignalOp, EventWaitOp, ForOp, HbmAccess, HbmAccessKind, LoadAsyncOp,
        LoadTileOp, PartStepOp, ReadIndexOp, RoleOp, StoreAsyncOp, StoreTileOp,
        StructuredTaskOpInterface, TasksOp, WaitOp,
    },
};

// =======================================================================
// What the Tasks of One `mkt.tasks` Do
// =======================================================================

/// What an `mkt.coord` stands for. Two coordinates always have the same value if and only if their
/// `Coord`s are equal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Coord {
    /// The position along grid axis `dim`, which has `bound` Tasks.
    Grid { dim: usize, bound: BoundExpr },
    /// One of `bound` steps. `of` is the step argument of a loop, or the result of an
    /// `mkt.part_step`.
    Step { of: Value, bound: BoundExpr },
}

impl Coord {
    /// The number of values that the coordinate takes.
    pub(super) fn bound(&self) -> &BoundExpr {
        match self {
            Self::Grid { bound, .. } | Self::Step { bound, .. } => bound,
        }
    }

    pub(super) fn is_always_zero(&self) -> bool {
        *self.bound() == BoundExpr::Static(1)
    }
}

/// The part of one buffer dimension that a tile covers.
#[derive(Clone)]
pub(super) enum DimBox {
    /// The single index 0.
    First,
    /// Every index.
    Whole,
    /// `[c * t, c * t + t)`.
    Tile(Coord, i64),
    /// Part `c` of slices whose sizes are known at run time. The slices of different `c` are
    /// disjoint, but need not cover the dimension.
    Slice(Coord),
}

/// The part of a buffer that one Task, or one stream step in it, loads, stores or updates.
pub(super) struct TileAccess {
    pub buffer: Value,
    /// One entry per dimension of the buffer.
    pub dims: Vec<DimBox>,
    pub loc: Location,
}

/// The Event that one Task, or one stream step in it, waits for or signals.
#[derive(Clone)]
pub(super) struct EventAccess {
    /// The `mkt.events` that it belongs to.
    pub events: Value,
    /// Its index along each dimension of the grid of Events: `Some((c, q))` is `c / q` and `None`
    /// is 0.
    pub dims: Vec<Option<(Coord, i64)>>,
    pub loc: Location,
}

pub(super) struct Load {
    pub tile: TileAccess,
    /// The waits that always come before this load.
    pub earlier_waits: Vec<EventAccess>,
}

pub(super) struct Signal {
    pub at: EventAccess,
    /// The buffers that the signalling role has stored to. Those stores have reached HBM.
    pub stored_buffers: Vec<Value>,
}

/// Everything that the Tasks of one `mkt.tasks` do to HBM buffers and Events.
#[derive(Default)]
pub(super) struct TaskAccesses {
    /// The number of Tasks along each grid axis.
    pub grid: Vec<BoundExpr>,
    pub loads: Vec<Load>,
    pub stores: Vec<TileAccess>,
    /// The parts of buffers that are read and overwritten in place.
    pub updates: Vec<TileAccess>,
    pub waits: Vec<EventAccess>,
    pub signals: Vec<Signal>,
}

// =======================================================================
// Collection
// =======================================================================

impl TaskAccesses {
    /// Collects the accesses of `tasks`. `roles` are its roles in Stage B, and empty in Stage A.
    pub(super) fn collect(ctx: &Context, tasks: TasksOp, roles: &[RoleOp]) -> Result<Self> {
        let grid = tasks.get_attr_grid(ctx).expect("verified TasksOp has grid");
        let mut accesses = Self {
            grid: grid.bounds().to_vec(),
            ..Self::default()
        };
        let scope = Scope::of_task(ctx, tasks, &accesses.grid);
        for &role in roles {
            let scope = scope.of_role(ctx, role);
            accesses.collect_body(ctx, role.get_entry_block(ctx), scope)?;
        }
        if roles.is_empty() {
            accesses.collect_body(ctx, tasks.get_body_block(ctx), scope)?;
        }
        Ok(accesses)
    }

    /// Collects the accesses of a body that runs sequentially.
    fn collect_body(
        &mut self,
        ctx: &Context,
        body: Ptr<BasicBlock>,
        mut scope: Scope,
    ) -> Result<()> {
        self.walk(ctx, body, &mut scope, &mut Progress::default(), false)
    }

    fn walk(
        &mut self,
        ctx: &Context,
        block: Ptr<BasicBlock>,
        scope: &mut Scope,
        progress: &mut Progress,
        in_loop: bool,
    ) -> Result<()> {
        let waits_before = progress.waits.len();
        for op in block.deref(ctx).iter(ctx) {
            let loc = op.deref(ctx).loc().clone();
            let structured = Operation::get_op_dyn(op, ctx);
            let structured = op_cast::<dyn StructuredTaskOpInterface>(&*structured);
            let writes = structured.is_some()
                || Operation::is_op::<StoreTileOp>(op, ctx)
                || Operation::is_op::<StoreAsyncOp>(op, ctx)
                || Operation::is_op::<EventSignalOp>(op, ctx);
            if in_loop && writes {
                let op_name = op_id_string(ctx, op);
                return verify_err!(loc, GraphVerifyErr::RepeatedHbmWrite { op_name });
            }

            if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
                let of = for_op.step_coord(ctx);
                let bound = for_op
                    .get_attr_bound(ctx)
                    .expect("verified ForOp has bound");
                let bound = bound.bound().clone();
                scope.coords.insert(of, Coord::Step { of, bound });
                self.walk(ctx, for_op.get_body_block(ctx), scope, progress, true)?;
            } else if let Some(part_step) = Operation::get_op::<PartStepOp>(op, ctx) {
                scope.enter_part_step(ctx, part_step)?;
            } else if let Some(read) = Operation::get_op::<ReadIndexOp>(op, ctx) {
                let (buffer, coords) = (read.buffer(ctx), read.coord_operands(ctx));
                let tile = scope.tile(buffer, &coords, read.get_attr_offset(ctx), loc)?;
                self.record_load(tile, progress);
                scope.read_indices.insert(read.get_result_index(ctx));
            } else if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
                let (events, coords) = (wait.event(ctx), wait.coord_operands(ctx));
                let at = scope.event(events, &coords, wait.get_attr_coord(ctx), loc)?;
                progress.waits.push(at.clone());
                self.waits.push(at);
            } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
                if !progress.running_stores.is_empty() {
                    return verify_err!(loc, GraphVerifyErr::SignalBeforeStoreComplete);
                }
                progress.has_signalled = true;
                let (events, coords) = (signal.event(ctx), signal.coord_operands(ctx));
                self.signals.push(Signal {
                    at: scope.event(events, &coords, signal.get_attr_coord(ctx), loc)?,
                    stored_buffers: progress.stored_buffers.clone(),
                });
            } else if let Some(load) = Operation::get_op::<LoadTileOp>(op, ctx) {
                let (buffer, coords) = (load.buffer(ctx), load.coord_operands(ctx));
                let tile = scope.tile(buffer, &coords, load.get_attr_offset(ctx), loc)?;
                self.record_load(tile, progress);
            } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
                let (buffer, coords) = (load.buffer(ctx), load.coord_operands(ctx));
                let tile = scope.tile(buffer, &coords, load.get_attr_offset(ctx), loc)?;
                self.record_load(tile, progress);
            } else if let Some(store) = Operation::get_op::<StoreTileOp>(op, ctx) {
                let (buffer, coords) = (store.buffer(ctx), store.coord_operands(ctx));
                scope.check_known(&coords, &loc)?;
                let tile = scope.tile(buffer, &coords, store.get_attr_offset(ctx), loc)?;
                progress.stored_buffers.push(tile.buffer);
                self.record_store(tile, progress)?;
            } else if let Some(store) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
                let (buffer, coords) = (store.buffer(ctx), store.coord_operands(ctx));
                scope.check_known(&coords, &loc)?;
                let tile = scope.tile(buffer, &coords, store.get_attr_offset(ctx), loc)?;
                let token = store.get_result_token(ctx);
                progress.running_stores.insert(token, tile.buffer);
                self.record_store(tile, progress)?;
            } else if let Some(wait) = Operation::get_op::<WaitOp>(op, ctx) {
                let stored = progress.running_stores.remove(&wait.token(ctx));
                progress.stored_buffers.extend(stored);
            } else if let Some(structured) = structured {
                for access in structured.hbm_accesses(ctx) {
                    let tile = scope.structured_tile(&access, loc.clone())?;
                    match access.kind {
                        HbmAccessKind::Load => self.record_load(tile, progress),
                        HbmAccessKind::Store => {
                            progress.stored_buffers.push(tile.buffer);
                            self.record_store(tile, progress)?;
                        }
                        HbmAccessKind::Update => self.updates.push(tile),
                    }
                }
            }
        }
        // A wait in a loop body only comes before the rest of its own step.
        progress.waits.truncate(waits_before);
        Ok(())
    }

    fn record_load(&mut self, tile: TileAccess, progress: &Progress) {
        let earlier_waits = progress.waits.clone();
        self.loads.push(Load {
            tile,
            earlier_waits,
        });
    }

    fn record_store(&mut self, tile: TileAccess, progress: &Progress) -> Result<()> {
        if progress.has_signalled {
            return verify_err!(tile.loc, GraphVerifyErr::SignalBeforeStoreComplete);
        }
        self.stores.push(tile);
        Ok(())
    }
}

/// What has happened before the current op of a sequential body.
#[derive(Default)]
struct Progress {
    waits: Vec<EventAccess>,
    /// The buffers of the stores that have started but not been waited for, by token.
    running_stores: HashMap<Value, Value>,
    /// The buffers of the stores that have completed.
    stored_buffers: Vec<Value>,
    has_signalled: bool,
}

// =======================================================================
// Scope
// =======================================================================

/// What the values that a Task body or a role can see stand for.
#[derive(Default)]
struct Scope {
    /// From a block argument to the buffer or `mkt.events` of the graph.
    graph_values: HashMap<Value, Value>,
    coords: HashMap<Value, Coord>,
    /// The coordinates whose value was read from HBM.
    read_indices: HashSet<Value>,
}

impl Scope {
    fn of_task(ctx: &Context, tasks: TasksOp, grid: &[BoundExpr]) -> Self {
        let body = tasks.get_body_block(ctx).deref(ctx);
        let operands = tasks.get_operation().deref(ctx);
        let coords = body.arguments().zip(grid.iter().cloned().enumerate());
        let graph_values = body.arguments().skip(grid.len()).zip(operands.operands());
        Self {
            coords: coords
                .map(|(arg, (dim, bound))| (arg, Coord::Grid { dim, bound }))
                .collect(),
            graph_values: graph_values.collect(),
            read_indices: HashSet::new(),
        }
    }

    /// The scope of `role` in a Task with this scope.
    fn of_role(&self, ctx: &Context, role: RoleOp) -> Self {
        let role_op = role.get_operation().deref(ctx);
        let entry = role.get_entry_block(ctx).deref(ctx);
        let mut scope = Self::default();
        for (outer, arg) in role_op.operands().zip(entry.arguments()) {
            if let Some(&graph_value) = self.graph_values.get(&outer) {
                scope.graph_values.insert(arg, graph_value);
            }
            if let Some(coord) = self.coords.get(&outer) {
                scope.coords.insert(arg, coord.clone());
            }
        }
        scope
    }

    /// Records what the result of `op` stands for: a step of the loop that the parts share.
    ///
    /// The parts run different steps, and together all of them, only if `op` counts the parts by a
    /// grid axis and each part runs exactly the steps that the op says.
    fn enter_part_step(&mut self, ctx: &Context, op: PartStepOp) -> Result<()> {
        let part = self.coords.get(&op.get_operand_part(ctx));
        let step = self.coords.get(&op.get_operand_step(ctx));
        let steps = op.steps(ctx);
        let bound = match (part, step) {
            (
                Some(Coord::Grid {
                    bound: BoundExpr::Static(parts),
                    ..
                }),
                Some(Coord::Step { bound, .. }),
            ) if *bound == BoundExpr::Static(steps) => parts.checked_mul(steps),
            _ => None,
        };
        let Some(bound) = bound.map(BoundExpr::Static) else {
            return verify_err!(op.loc(ctx), GraphVerifyErr::PartStepMismatch);
        };
        let of = op.get_result_whole_step(ctx);
        self.coords.insert(of, Coord::Step { of, bound });
        Ok(())
    }

    /// What `coord` stands for. An error if that is only known when the graph runs.
    fn coord(&self, coord: Value, loc: &Location) -> Result<Coord> {
        match self.coords.get(&coord) {
            Some(known) => Ok(known.clone()),
            None => verify_err!(loc.clone(), GraphVerifyErr::MisusedReadIndex),
        }
    }

    /// Checks that no coordinate in `coords` was read from HBM.
    fn check_known(&self, coords: &[Value], loc: &Location) -> Result<()> {
        coords
            .iter()
            .try_for_each(|&coord| self.coord(coord, loc).map(|_| ()))
    }

    fn tile(
        &self,
        buffer: Value,
        coords: &[Value],
        offset: Option<TileOffsetAttr>,
        loc: Location,
    ) -> Result<TileAccess> {
        let offset = offset.expect("verified transfer has an offset");
        let dims = offset.entries().iter().map(|entry| {
            Ok(match *entry {
                DimTileOffset::Zero => DimBox::First,
                DimTileOffset::All => DimBox::Whole,
                DimTileOffset::Index { arg_idx }
                    if self.read_indices.contains(&coords[arg_idx]) =>
                {
                    DimBox::Whole
                }
                DimTileOffset::Index { arg_idx } => {
                    DimBox::Tile(self.coord(coords[arg_idx], &loc)?, 1)
                }
                DimTileOffset::Scaled { arg_idx, stride } => {
                    DimBox::Tile(self.coord(coords[arg_idx], &loc)?, stride)
                }
            })
        });
        Ok(TileAccess {
            buffer: self.graph_values[&buffer],
            dims: dims.collect::<Result<_>>()?,
            loc,
        })
    }

    fn structured_tile(&self, access: &HbmAccess, loc: Location) -> Result<TileAccess> {
        let dims = access.dims.iter().map(|dim| {
            Ok(match *dim {
                DimFootprint::Whole => DimBox::Whole,
                DimFootprint::Tile { coord, size } => DimBox::Tile(self.coord(coord, &loc)?, size),
                DimFootprint::Slice { coord } => DimBox::Slice(self.coord(coord, &loc)?),
            })
        });
        Ok(TileAccess {
            buffer: self.graph_values[&access.buffer],
            dims: dims.collect::<Result<_>>()?,
            loc,
        })
    }

    fn event(
        &self,
        events: Value,
        coords: &[Value],
        coord: Option<EventCoordAttr>,
        loc: Location,
    ) -> Result<EventAccess> {
        let coord = coord.expect("verified Event op has a coord");
        let dims = coord.entries().iter().map(|entry| {
            Ok(match *entry {
                DimEventCoord::Zero => None,
                DimEventCoord::Div { arg_idx, divisor } => {
                    Some((self.coord(coords[arg_idx], &loc)?, divisor))
                }
            })
        });
        Ok(EventAccess {
            events: self.graph_values[&events],
            dims: dims.collect::<Result<_>>()?,
            loc,
        })
    }
}
