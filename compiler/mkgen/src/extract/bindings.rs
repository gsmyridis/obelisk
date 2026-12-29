//! What the values inside a Task or a role stand for.
//!
//! Task and role bodies are isolated: they see the outside only through block arguments. A
//! reader that follows a buffer or a channel into a role therefore needs to know which argument
//! is which. [`Bindings`] holds that for one scope, and entering a scope builds the next one.

use std::collections::HashMap;

use dialect_mkt::{
    DimEventCoord, DimTileOffset, EventCoordAttr, EventSignalOp, EventWaitOp, RoleOp, TasksOp,
    TileOffsetAttr,
};
use pliron::{context::Context, op::Op, value::Value};

use crate::{
    CodegenErr,
    plan::{BufferId, EventRef, TaskCoord, TileTransfer},
};

/// What one value stands for.
#[derive(Debug, Clone, Copy)]
pub enum Binding {
    Coord(TaskCoord),
    /// Which part of a split Task this is.
    Part,
    Buffer(BufferId),
    /// The Event family with this index.
    Events(usize),
    /// The writing end of the Task's channel with this index.
    ChannelTx(usize),
    /// The reading end.
    ChannelRx(usize),
}

/// The known values of one scope.
#[derive(Default, Clone)]
pub struct Bindings(HashMap<Value, Binding>);

impl Bindings {
    pub fn bind(&mut self, value: Value, binding: Binding) {
        self.0.insert(value, binding);
    }

    /// The scope of a Task's body, whose arguments are its `grid_rank` coordinates, then its
    /// operands.
    pub fn enter_task(
        &self,
        ctx: &Context,
        task: TasksOp,
        grid_rank: usize,
        task_name: &str,
    ) -> Result<Self, CodegenErr> {
        const COORDS: [Binding; 3] = [
            Binding::Coord(TaskCoord::GridRow),
            Binding::Coord(TaskCoord::GridColumn),
            Binding::Part,
        ];
        if grid_rank > COORDS.len() {
            return Err(CodegenErr::unsupported(format!(
                "task `@{task_name}` has a {grid_rank}D grid; at most 2D is supported, and a third axis for parts"
            )));
        }
        let mut inner = Self::default();
        let body = task.get_body_block(ctx).deref(ctx);
        for (arg, coord) in body.arguments().zip(COORDS).take(grid_rank) {
            inner.bind(arg, coord);
        }
        let operands = task.get_operation().deref(ctx);
        for (i, (operand, arg)) in operands
            .operands()
            .zip(body.arguments().skip(grid_rank))
            .enumerate()
        {
            let binding = self.0.get(&operand).ok_or_else(|| {
                CodegenErr::unsupported(format!("task `@{task_name}` captures unknown operand {i}"))
            })?;
            inner.bind(arg, *binding);
        }
        Ok(inner)
    }

    /// The scope of a role's body, whose arguments are its operands.
    pub fn enter_role(&self, ctx: &Context, role: RoleOp) -> Self {
        let entry = role.get_entry_block(ctx).deref(ctx);
        let op = role.get_operation().deref(ctx);
        let known = op
            .operands()
            .zip(entry.arguments())
            .filter_map(|(operand, arg)| Some((arg, *self.0.get(&operand)?)));
        Self(known.collect())
    }

    /// The channel that `tx` writes to.
    pub fn written_channel(&self, tx: Value) -> Option<usize> {
        match self.0.get(&tx) {
            Some(&Binding::ChannelTx(channel)) => Some(channel),
            _ => None,
        }
    }

    /// The channel that `rx` reads from.
    pub fn read_channel(&self, rx: Value) -> Option<usize> {
        match self.0.get(&rx) {
            Some(&Binding::ChannelRx(channel)) => Some(channel),
            _ => None,
        }
    }

    pub fn buffer(&self, value: Value) -> Result<BufferId, CodegenErr> {
        match self.0.get(&value) {
            Some(&Binding::Buffer(id)) => Ok(id),
            _ => Err(CodegenErr::unsupported(
                "an op references an unknown buffer",
            )),
        }
    }

    pub fn awaited_event(&self, ctx: &Context, op: EventWaitOp) -> Result<EventRef, CodegenErr> {
        self.event_ref(
            op.event(ctx),
            &op.coord_operands(ctx),
            op.get_attr_coord(ctx),
        )
    }

    pub fn signalled_event(
        &self,
        ctx: &Context,
        op: EventSignalOp,
    ) -> Result<EventRef, CodegenErr> {
        self.event_ref(
            op.event(ctx),
            &op.coord_operands(ctx),
            op.get_attr_coord(ctx),
        )
    }

    fn event_ref(
        &self,
        events: Value,
        coords: &[Value],
        map: Option<EventCoordAttr>,
    ) -> Result<EventRef, CodegenErr> {
        let Some(&Binding::Events(family)) = self.0.get(&events) else {
            return Err(CodegenErr::unsupported(
                "event_wait/signal references unknown event",
            ));
        };
        let map = map
            .ok_or_else(|| CodegenErr::unsupported("event_wait/signal missing coord attribute"))?;
        let coords = map
            .entries()
            .iter()
            .map(|entry| match *entry {
                DimEventCoord::Div { arg_idx, divisor } => {
                    Ok(Some((self.coord(coords[arg_idx])?, divisor)))
                }
                DimEventCoord::Zero => Ok(None),
            })
            .collect::<Result<_, CodegenErr>>()?;
        Ok(EventRef { family, coords })
    }

    /// The transfer between a page and the tile of `buffer` at `offset`.
    pub fn transfer(
        &self,
        buffer: Value,
        coords: &[Value],
        offset: Option<TileOffsetAttr>,
    ) -> Result<TileTransfer, CodegenErr> {
        let offset =
            offset.ok_or_else(|| CodegenErr::unsupported("transfer missing offset attribute"))?;
        let [row, col] = match *offset.entries() {
            [col] => [DimTileOffset::Zero, col],
            [row, col] => [row, col],
            _ => {
                return Err(CodegenErr::unsupported(
                    "only 1D and 2D tile offsets are supported",
                ));
            }
        };
        let scaled = |entry| match entry {
            DimTileOffset::Scaled { arg_idx, stride } => {
                Ok(Some((self.coord(coords[arg_idx])?, stride)))
            }
            DimTileOffset::Zero => Ok(None),
            DimTileOffset::Index { .. } | DimTileOffset::All => Err(CodegenErr::unsupported(
                "only a partial result may be addressed by a single index",
            )),
        };
        Ok(TileTransfer {
            buffer: self.buffer(buffer)?,
            offsets: [scaled(row)?, scaled(col)?],
        })
    }

    /// Whether `value` says which part of a split Task this is.
    pub fn is_part(&self, value: Value) -> bool {
        matches!(self.0.get(&value), Some(Binding::Part))
    }

    pub fn coord(&self, value: Value) -> Result<TaskCoord, CodegenErr> {
        match self.0.get(&value) {
            Some(&Binding::Coord(coord)) => Ok(coord),
            _ => Err(CodegenErr::unsupported(
                "coordinate operand is neither a grid coord nor loop step",
            )),
        }
    }
}
