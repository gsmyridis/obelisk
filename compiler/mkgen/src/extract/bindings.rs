//! What the values inside a Task or a role stand for.
//!
//! Task and role bodies are isolated: they see the outside only through block arguments. A
//! reader that follows a buffer or a channel into a role therefore needs to know which argument
//! is which. [`Bindings`] holds that for one scope, and entering a scope builds the next one.

use std::collections::HashMap;

use common::{Dim, TypeExt};
use dialect_mkt::{
    DimEventCoord, DimTileOffset, EventCoordAttr, EventSignalOp, EventWaitOp, HbmBufferType,
    ReadIndexOp, RoleOp, TasksOp, TileOffsetAttr,
};
use pliron::{context::Context, op::Op, value::Value};

use crate::{
    CodegenErr,
    plan::{BufferId, EventRef, IndexRead, StackedMatrix, TaskCoord, TileTransfer},
};

/// What one value stands for.
#[derive(Debug, Clone, Copy)]
pub enum Binding {
    Coord(TaskCoord),
    /// Which part of a split Task this is.
    Part,
    Buffer(BufferId),
    /// The integer that the index read with this position gives.
    Index(usize),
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

    /// The scope of a Task's body, whose arguments are the coordinates of its grid, which stand for
    /// `coords`, then its operands.
    pub fn enter_task(
        &self,
        ctx: &Context,
        task: TasksOp,
        coords: &[Binding],
        task_name: &str,
    ) -> Result<Self, CodegenErr> {
        let mut inner = Self::default();
        let body = task.get_body_block(ctx).deref(ctx);
        for (arg, &coord) in body.arguments().zip(coords) {
            inner.bind(arg, coord);
        }
        let operands = task.get_operation().deref(ctx);
        for (i, (operand, arg)) in operands
            .operands()
            .zip(body.arguments().skip(coords.len()))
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
                    Ok(match self.coord(coords[arg_idx])? {
                        TaskCoord::RowQuotient(n) => Some((TaskCoord::GridRow, n * divisor)),
                        TaskCoord::RowRemainder(n) if divisor >= n => None,
                        coord => Some((coord, divisor)),
                    })
                }
                DimEventCoord::Zero => Ok(None),
            })
            .collect::<Result<_, CodegenErr>>()?;
        Ok(EventRef { family, coords })
    }

    /// The transfer between a page and the tile of `buffer` at `offset`.
    pub fn transfer(
        &self,
        ctx: &Context,
        buffer: Value,
        coords: &[Value],
        offset: Option<TileOffsetAttr>,
    ) -> Result<TileTransfer, CodegenErr> {
        let offset =
            offset.ok_or_else(|| CodegenErr::unsupported("transfer missing offset attribute"))?;
        let shape = buffer_shape(ctx, buffer)?;
        let (&col, leading) = offset
            .entries()
            .split_last()
            .ok_or_else(|| CodegenErr::unsupported("a transfer of a buffer without dimensions"))?;
        let mut matrix = None;
        let mut rows = Vec::new();
        for (i, &entry) in leading.iter().enumerate() {
            if let DimTileOffset::Index { arg_idx } = entry
                && let Some(&Binding::Index(index_read)) = self.0.get(&coords[arg_idx])
            {
                let rows = rows_per_step(&shape, i)?;
                if i > 0 {
                    return Err(CodegenErr::unsupported(
                        "only the first dimension of a buffer may be indexed by a value that was read",
                    ));
                }
                matrix = Some(StackedMatrix { index_read, rows });
            } else if let Some((coord, stride)) = self.offset(entry, coords)? {
                rows.push((coord, stride * rows_per_step(&shape, i)?));
            }
        }
        Ok(TileTransfer {
            buffer: self.buffer(buffer)?,
            matrix,
            offsets: [joined(&rows)?, self.offset(col, coords)?],
        })
    }

    /// The element that `op` reads.
    pub fn index_read(&self, ctx: &Context, op: ReadIndexOp) -> Result<IndexRead, CodegenErr> {
        let offset = op
            .get_attr_offset(ctx)
            .ok_or_else(|| CodegenErr::unsupported("read_index missing offset attribute"))?;
        let coords = op.coord_operands(ctx);
        let mut shape = buffer_shape(ctx, op.buffer(ctx))?;
        // As if each element was a row.
        shape.push(Dim::Static(1));
        let mut elements = Vec::new();
        for (i, &entry) in offset.entries().iter().enumerate() {
            if let Some((coord, stride)) = self.offset(entry, &coords)? {
                elements.push((coord, stride * rows_per_step(&shape, i)?));
            }
        }
        Ok(IndexRead {
            buffer: self.buffer(op.buffer(ctx))?,
            element: joined(&elements)?,
        })
    }

    /// Where a tile starts along one dimension.
    fn offset(
        &self,
        entry: DimTileOffset,
        coords: &[Value],
    ) -> Result<Option<(TaskCoord, i64)>, CodegenErr> {
        match entry {
            DimTileOffset::Scaled { arg_idx, stride } => {
                Ok(Some((self.coord(coords[arg_idx])?, stride)))
            }
            DimTileOffset::Index { arg_idx } => Ok(Some((self.coord(coords[arg_idx])?, 1))),
            DimTileOffset::Zero => Ok(None),
            DimTileOffset::All => Err(CodegenErr::unsupported(
                "only a partial result may be addressed as a whole",
            )),
        }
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

// =======================================================================
// Buffers as Matrices
// =======================================================================

fn buffer_shape(ctx: &Context, buffer: Value) -> Result<Vec<Dim>, CodegenErr> {
    let ty = HbmBufferType::of_value(ctx, buffer)
        .map_err(|_| CodegenErr::unsupported("a transfer of something else than a buffer"))?;
    Ok(ty.shape().to_vec())
}

/// How many rows one step along dimension `i` skips, where every position along all dimensions but
/// the last is a row.
fn rows_per_step(shape: &[Dim], i: usize) -> Result<i64, CodegenErr> {
    let inner = shape[i + 1..shape.len() - 1].iter().map(|dim| match dim {
        Dim::Static(n) => Ok(*n),
        Dim::Symbolic(_) => Err(CodegenErr::unsupported(
            "only the first dimension of a buffer with more than two may be symbolic",
        )),
    });
    inner.product()
}

/// The sum of `terms`, each `(c, s)` for `c * s`, as one such term.
fn joined(terms: &[(TaskCoord, i64)]) -> Result<Option<(TaskCoord, i64)>, CodegenErr> {
    use TaskCoord::{GridRow, RowQuotient, RowRemainder};
    match *terms {
        [] => Ok(None),
        [term] => Ok(Some(term)),
        [(RowQuotient(n), outer), (RowRemainder(m), stride)] if n == m && outer == n * stride => {
            Ok(Some((GridRow, stride)))
        }
        _ => Err(CodegenErr::unsupported(
            "a tile whose row depends on more than one coordinate",
        )),
    }
}
