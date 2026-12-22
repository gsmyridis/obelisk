//! Inter-SM `mkt` operations: `mkt.graph`, `mkt.alloca`, `mkt.event_family`,
//! `mkt.task_family`, `mkt.event_wait`, and `mkt.event_signal`.

use common::TypeExt;
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::{
        IsolatedFromAboveInterface, NOpdsInterface, NResultsInterface, NoTerminatorInterface,
        OneRegionInterface, OneResultInterface, SingleBlockRegionInterface, SymbolOpInterface,
    },
    common_traits::{Named, Verify},
    context::{Context, Ptr},
    derive::pliron_op,
    graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{immutable::walk_op, walk_advance, walk_break},
    },
    ident,
    identifier::Identifier,
    input_err_noloc,
    linked_list::ContainsLinkedList,
    location::Location,
    op::Op,
    operation::Operation,
    result::{Error, Result},
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    attributes::{BoundsAttr, EventCoordAttr, EventCoordEntry, EventTriggerAttr},
    ops::{ATTR_KEY_COORD, control::YieldOp},
    types::{CoordType, EventType, GBufferType},
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MktGraphOpErr {
    #[error("mkt.graph entry block argument {index} must have type mkt.gbuffer")]
    NonGBufGraphArg { index: usize },
    #[error("mkt.graph body uses `{value}` defined outside the graph")]
    GraphUsesOuterValue { value: String },
    #[error("mkt.event_family trigger rank ({triggers}) does not match event rank ({rank})")]
    EventTriggerRankMismatch { triggers: usize, rank: usize },
    #[error("mkt.task_family grid rank ({grid}) + operands ({operands}) != body args ({args})")]
    TaskBodyArgCountMismatch {
        grid: usize,
        operands: usize,
        args: usize,
    },
    #[error("mkt.task_family body arg {index} has unexpected type")]
    TaskBodyArgTypeMismatch { index: usize },
    #[error("mkt.task_family body must end in mkt.yield ()")]
    TaskMissingUnitYield,
    #[error("mkt.task_family body uses `{value}` defined outside the task family")]
    TaskUsesOuterValue { value: String },
    #[error("{op_name} operand 0 must have type mkt.event")]
    NonEventOperand { op_name: &'static str },
    #[error("{op_name} coordinate operand {index} must have type mkt.coord")]
    NonCoordOperand { op_name: &'static str, index: usize },
    #[error("{op_name} coord map rank ({map_rank}) does not match event rank ({event_rank})")]
    EventCoordRankMismatch {
        op_name: &'static str,
        map_rank: usize,
        event_rank: usize,
    },
    #[error("{op_name} coord entry references c{arg_idx}, out of bounds for {num_coords} coords")]
    EventCoordIndexOutOfBounds {
        op_name: &'static str,
        arg_idx: usize,
        num_coords: usize,
    },
}

// =======================================================================
// Isolation helper (shared with `RoleOp`)
// =======================================================================

pub(crate) fn verify_isolated_from_above(
    ctx: &Context,
    root: Ptr<Operation>,
    make_err: impl Fn(Location, String) -> Error,
) -> Result<()> {
    struct State<'a, F> {
        root: Ptr<Operation>,
        make_err: &'a F,
        err: Option<Error>,
    }

    let mut state = State {
        root,
        make_err: &make_err,
        err: None,
    };

    let _ = walk_op(
        ctx,
        &mut state,
        &WALKCONFIG_PREORDER_FORWARD,
        root,
        |ctx, st, node| {
            let IRNode::Operation(op) = node else {
                return walk_advance();
            };
            if op == st.root {
                return walk_advance();
            }
            let op_ref = op.deref(ctx);
            for idx in 0..op_ref.get_num_operands() {
                let val = op_ref.get_operand(idx);
                if !value_defined_inside(ctx, val, st.root) {
                    st.err = Some((st.make_err)(
                        op_ref.loc().clone(),
                        val.unique_name(ctx).to_string(),
                    ));
                    return walk_break(());
                }
            }
            walk_advance()
        },
    );

    match state.err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn value_defined_inside(ctx: &Context, val: Value, root: Ptr<Operation>) -> bool {
    let mut region = val.get_parent_region(ctx);
    while let Some(r) = region {
        let parent_op = r.deref(ctx).get_parent_op();
        if parent_op == root {
            return true;
        }
        region = parent_op.deref(ctx).get_parent_region(ctx);
    }
    false
}

// =======================================================================
// MktGraphOp (`mkt.graph`)
// =======================================================================

/// Top-level bufferized megakernel graph container (`mkt.graph`).
///
/// Its single `^entry` block takes every external input and output
/// [`GBufferType`] as block arguments (inputs first, outputs last), allocates
/// intermediate `mkt.alloca` buffers, declares `mkt.event_family` counters,
/// and launches parametric `mkt.task_family`s.
#[pliron_op(
    name = "mkt.graph",
    format = "attr_dict ` ` region($0)",
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        NoTerminatorInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NOpdsInterface<0>,
        NResultsInterface<0>,
    ],
)]
#[derive(Debug)]
pub struct MktGraphOp;

impl MktGraphOp {
    /// Creates an empty `mkt.graph` with the given symbol name and external
    /// [`GBufferType`] block arguments (inputs followed by outputs).
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        gbuf_arg_types: Vec<TypeHandle>,
    ) -> Result<Self> {
        for (index, &ty) in gbuf_arg_types.iter().enumerate() {
            if !ty.deref(ctx).is::<GBufferType>() {
                return input_err_noloc!(MktGraphOpErr::NonGBufGraphArg { index });
            }
        }
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 1);
        let graph = Self { op };
        graph.set_symbol_name(ctx, name);

        let entry = BasicBlock::new(ctx, Some(ident!("entry")), gbuf_arg_types);
        entry.insert_at_front(graph.get_region(ctx), ctx);
        Ok(graph)
    }

    pub fn get_entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }
}

impl Verify for MktGraphOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let entry = self.get_entry_block(ctx);
        let arg_tys: Vec<TypeHandle> = {
            let b = entry.deref(ctx);
            (0..b.get_num_arguments())
                .map(|i| b.get_argument(i).get_type(ctx))
                .collect()
        };
        for (index, ty) in arg_tys.into_iter().enumerate() {
            if !ty.deref(ctx).is::<GBufferType>() {
                return verify_err!(self.loc(ctx), MktGraphOpErr::NonGBufGraphArg { index });
            }
        }
        verify_isolated_from_above(ctx, self.get_operation(), |loc, value| {
            verify_error!(loc, MktGraphOpErr::GraphUsesOuterValue { value })
        })
    }
}

// =======================================================================
// AllocaOp (`mkt.alloca`)
// =======================================================================

/// Allocates a Stage-1 logical HBM buffer (`mkt.gbuffer`) inside an `mkt.graph`.
#[pliron_op(
    name = "mkt.alloca",
    format = "`: ` type($0)",
    results = (buf: GBufferType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct AllocaOp;

impl AllocaOp {
    pub fn new(ctx: &mut Context, gbuf_ty: TypedHandle<GBufferType>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![gbuf_ty.into()],
            vec![],
            vec![],
            0,
        );
        Self { op }
    }
}

// =======================================================================
// EventFamilyOp (`mkt.event_family`)
// =======================================================================

/// Declares a parametric cross-SM Event family (`mkt.event`) with compile-time
/// constant per-dimension trigger counts (`mkt.triggers`).
#[pliron_op(
    name = "mkt.event_family",
    format = "attr($triggers, $EventTriggerAttr) ` : ` type($0)",
    attributes = (triggers: EventTriggerAttr),
    results = (event: EventType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
)]
#[derive(Debug)]
pub struct EventFamilyOp;

impl EventFamilyOp {
    pub fn new(
        ctx: &mut Context,
        event_ty: TypedHandle<EventType>,
        triggers: EventTriggerAttr,
    ) -> Result<Self> {
        let rank = event_ty.deref(ctx).rank();
        if triggers.triggers().len() != rank {
            return input_err_noloc!(MktGraphOpErr::EventTriggerRankMismatch {
                triggers: triggers.triggers().len(),
                rank,
            });
        }
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![event_ty.into()],
            vec![],
            vec![],
            0,
        );
        let ev = Self { op };
        ev.set_attr_triggers(ctx, triggers);
        Ok(ev)
    }
}

impl Verify for EventFamilyOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let ev_ty = EventType::of_value(ctx, self.get_result_event(ctx))?;
        let rank = ev_ty.rank();
        let Some(triggers) = self.get_attr_triggers(ctx) else {
            return verify_err!(
                self.loc(ctx),
                MktGraphOpErr::EventTriggerRankMismatch { triggers: 0, rank }
            );
        };
        triggers.verify(ctx)?;
        if triggers.triggers().len() != rank {
            return verify_err!(
                self.loc(ctx),
                MktGraphOpErr::EventTriggerRankMismatch {
                    triggers: triggers.triggers().len(),
                    rank,
                }
            );
        }
        Ok(())
    }
}

// =======================================================================
// TaskFamilyOp (`mkt.task_family`)
// =======================================================================

/// Parametric family of Tasks indexed by `grid` bounds (`mkt.bounds`).
///
/// The single `^body` block receives `grid.len()` [`CoordType`] arguments
/// followed by one block argument per captured operand (`mkt.gbuffer` / `mkt.event`),
/// and ends in `mkt.yield ()`.
#[pliron_op(
    name = "mkt.task_family",
    format = "`(` operands(CharSpace(`,`)) `) ` attr_dict ` ` region($0)",
    attributes = (grid: BoundsAttr),
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NResultsInterface<0>,
    ],
)]
#[derive(Debug)]
pub struct TaskFamilyOp;

impl TaskFamilyOp {
    /// Creates an `mkt.task_family` with an empty `^body` block whose arguments
    /// are `[grid.len() × mkt.coord, ...operand_types]`.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        operands: Vec<Value>,
        grid: BoundsAttr,
    ) -> Result<Self> {
        grid.verify(ctx)?;
        let coord_ty: TypeHandle = CoordType::get(ctx).into();
        let mut arg_tys = Vec::with_capacity(grid.bounds().len() + operands.len());
        arg_tys.resize(grid.bounds().len(), coord_ty);
        for &v in &operands {
            arg_tys.push(v.get_type(ctx));
        }

        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            1,
        );
        let task = Self { op };
        task.set_symbol_name(ctx, name);
        task.set_attr_grid(ctx, grid);

        let body = BasicBlock::new(ctx, Some(ident!("body")), arg_tys);
        body.insert_at_front(task.get_region(ctx), ctx);
        Ok(task)
    }

    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    pub fn grid_rank(&self, ctx: &Context) -> usize {
        self.get_attr_grid(ctx)
            .map(|g| g.bounds().len())
            .unwrap_or(0)
    }
}

impl Verify for TaskFamilyOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let grid_len = {
            let Some(grid) = self.get_attr_grid(ctx) else {
                return verify_err!(loc, "mkt.task_family is missing `grid` attribute");
            };
            grid.verify(ctx)?;
            grid.bounds().len()
        };

        let op_ref = self.get_operation().deref(ctx);
        let num_opds = op_ref.get_num_operands();
        let opd_tys: Vec<TypeHandle> = (0..num_opds)
            .map(|i| op_ref.get_operand(i).get_type(ctx))
            .collect();
        drop(op_ref);

        let body = self.get_body_block(ctx);
        let arg_tys: Vec<TypeHandle> = {
            let b = body.deref(ctx);
            (0..b.get_num_arguments())
                .map(|i| b.get_argument(i).get_type(ctx))
                .collect()
        };
        if arg_tys.len() != grid_len + num_opds {
            return verify_err!(
                loc,
                MktGraphOpErr::TaskBodyArgCountMismatch {
                    grid: grid_len,
                    operands: num_opds,
                    args: arg_tys.len(),
                }
            );
        }
        let coord_ty: TypeHandle = CoordType::get(ctx).into();
        for (index, &ty) in arg_tys.iter().take(grid_len).enumerate() {
            if ty != coord_ty {
                return verify_err!(loc, MktGraphOpErr::TaskBodyArgTypeMismatch { index });
            }
        }
        for (i, (&got, &expected)) in arg_tys.iter().skip(grid_len).zip(&opd_tys).enumerate() {
            if got != expected {
                return verify_err!(
                    loc,
                    MktGraphOpErr::TaskBodyArgTypeMismatch {
                        index: grid_len + i
                    }
                );
            }
        }

        let Some(tail) = body.deref(ctx).get_tail() else {
            return verify_err!(loc, MktGraphOpErr::TaskMissingUnitYield);
        };
        if !Operation::is_op::<YieldOp>(tail, ctx) || tail.deref(ctx).get_num_operands() != 0 {
            return verify_err!(loc, MktGraphOpErr::TaskMissingUnitYield);
        }

        verify_isolated_from_above(ctx, self.get_operation(), |loc, value| {
            verify_error!(loc, MktGraphOpErr::TaskUsesOuterValue { value })
        })
    }
}

// =======================================================================
// EventWaitOp (`mkt.event_wait`) & EventSignalOp (`mkt.event_signal`)
// =======================================================================

fn verify_event_sync_op(
    ctx: &Context,
    op: Ptr<Operation>,
    op_name: &'static str,
    coord: Option<&EventCoordAttr>,
) -> Result<()> {
    let op_ref = op.deref(ctx);
    let loc = op_ref.loc().clone();
    if op_ref.get_num_operands() == 0 {
        return verify_err!(loc, MktGraphOpErr::NonEventOperand { op_name });
    }
    let ev_val = op_ref.get_operand(0);
    let Ok(ev_ty) = EventType::of_value(ctx, ev_val) else {
        return verify_err!(loc, MktGraphOpErr::NonEventOperand { op_name });
    };
    let event_rank = ev_ty.rank();
    drop(ev_ty);

    let num_coords = op_ref.get_num_operands() - 1;
    let coord_ty: TypeHandle = CoordType::get(ctx).into();
    for i in 0..num_coords {
        if op_ref.get_operand(1 + i).get_type(ctx) != coord_ty {
            return verify_err!(loc, MktGraphOpErr::NonCoordOperand { op_name, index: i });
        }
    }
    drop(op_ref);

    let Some(coord) = coord else {
        return verify_err!(
            loc,
            MktGraphOpErr::EventCoordRankMismatch {
                op_name,
                map_rank: 0,
                event_rank,
            }
        );
    };
    coord.verify(ctx)?;
    if coord.entries().len() != event_rank {
        return verify_err!(
            loc,
            MktGraphOpErr::EventCoordRankMismatch {
                op_name,
                map_rank: coord.entries().len(),
                event_rank,
            }
        );
    }
    for &entry in coord.entries() {
        if let EventCoordEntry::Div { arg_idx, .. } = entry
            && arg_idx >= num_coords
        {
            return verify_err!(
                loc,
                MktGraphOpErr::EventCoordIndexOutOfBounds {
                    op_name,
                    arg_idx,
                    num_coords,
                }
            );
        }
    }
    Ok(())
}

/// Waits until cross-SM Event `ev[coord]` reaches its trigger count.
#[pliron_op(
    name = "mkt.event_wait",
    format = "`(` operands(CharSpace(`,`)) `) ` attr($coord, $EventCoordAttr)",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct EventWaitOp;

impl EventWaitOp {
    pub fn new(
        ctx: &mut Context,
        event: Value,
        coords: Vec<Value>,
        coord: EventCoordAttr,
    ) -> Result<Self> {
        let mut operands = Vec::with_capacity(1 + coords.len());
        operands.push(event);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        let wait = Self { op };
        wait.set_attr_coord(ctx, coord);
        wait.verify(ctx)?;
        Ok(wait)
    }

    pub fn get_attr_coord(&self, ctx: &Context) -> Option<EventCoordAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<EventCoordAttr>(&ATTR_KEY_COORD)
            .cloned()
    }

    pub fn set_attr_coord(&self, ctx: &mut Context, coord: EventCoordAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_COORD.clone(), coord);
    }

    pub fn event(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        let op_ref = self.get_operation().deref(ctx);
        (1..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    }
}

impl Verify for EventWaitOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let coord = self.get_attr_coord(ctx);
        verify_event_sync_op(ctx, self.get_operation(), "mkt.event_wait", coord.as_ref())
    }
}

/// Atomically increments cross-SM Event `ev[coord]` after writes complete.
#[pliron_op(
    name = "mkt.event_signal",
    format = "`(` operands(CharSpace(`,`)) `) ` attr($coord, $EventCoordAttr)",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct EventSignalOp;

impl EventSignalOp {
    pub fn new(
        ctx: &mut Context,
        event: Value,
        coords: Vec<Value>,
        coord: EventCoordAttr,
    ) -> Result<Self> {
        let mut operands = Vec::with_capacity(1 + coords.len());
        operands.push(event);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        let sig = Self { op };
        sig.set_attr_coord(ctx, coord);
        sig.verify(ctx)?;
        Ok(sig)
    }

    pub fn get_attr_coord(&self, ctx: &Context) -> Option<EventCoordAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<EventCoordAttr>(&ATTR_KEY_COORD)
            .cloned()
    }

    pub fn set_attr_coord(&self, ctx: &mut Context, coord: EventCoordAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_COORD.clone(), coord);
    }

    pub fn event(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        let op_ref = self.get_operation().deref(ctx);
        (1..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    }
}

impl Verify for EventSignalOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let coord = self.get_attr_coord(ctx);
        verify_event_sync_op(
            ctx,
            self.get_operation(),
            "mkt.event_signal",
            coord.as_ref(),
        )
    }
}
