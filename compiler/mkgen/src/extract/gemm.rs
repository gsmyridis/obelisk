//! Reads a warp-specialized GEMM Task: its channels, its `@loader` and its `@storer`.
//! [`consumer`](super::consumer) reads the third role.
//!
//! The consumer says what each channel is for; the loader says what fills it. Joining the two
//! gives every channel its place in [`GemmTask`].

use std::collections::HashMap;

use common::{DType, TypeExt};
use dialect_mkt::{
    BoundExpr, ChannelAcquireOp, ChannelOp, ChannelPopOp, ChannelPushAsyncOp, ChannelReleaseOp,
    ChannelTxType, EventSignalOp, EventWaitOp, ForOp, LoadAsyncOp, PartStepOp, ReadIndexOp,
    RoleBudget, RoleEndOp, RoleKind, RoleOp, StoreAsyncOp, TasksOp, WaitOp, YieldOp,
};
use pliron::{
    context::{Context, Ptr},
    operation::Operation,
    value::Value,
};

use super::{
    bindings::{Binding, Bindings},
    consumer::{StreamLoop, read_consumer},
    mxfp4, set_once, unexpected_op,
};
use crate::{
    CodegenErr,
    elementwise::ElementwiseFn,
    plan::{
        Channel, EventRef, GemmTask, IndexRead, LhsMap, RhsFormat, TaskCoord, TaskFamily, TaskKind,
        TileInput, TileTransfer,
    },
};

pub fn read_task(
    ctx: &Context,
    index: usize,
    name: String,
    task: TasksOp,
    grid: &[BoundExpr],
    bindings: Bindings,
) -> Result<TaskFamily, CodegenErr> {
    let unsupported = |detail: &str| CodegenErr::unsupported(format!("task `@{name}` {detail}"));
    let [grid_m, grid_n] = grid else {
        return Err(unsupported("must have a 2D grid"));
    };
    let shell = read_shell(ctx, &name, task, bindings)?;
    let storer = shell
        .storer
        .ok_or_else(|| unsupported("missing @storer role"))?;
    let mut loader = read_loader(ctx, &name, shell.loader.op, &shell.bindings, false)?;
    let consumer = read_consumer(ctx, &name, shell.consumer.op, &shell.bindings, &loader)?;
    let stored = read_storer(ctx, &name, storer.op, &shell.bindings, consumer.out)?;

    let side = consumer
        .side
        .iter()
        .map(|&channel| loader.take_input(&name, &shell.channels, channel, false))
        .collect::<Result<Vec<_>, _>>()?;
    let task_waits = std::mem::take(&mut loader.task_waits);
    let gemm = Products {
        stream: consumer.stream,
        loader,
        channels: &shell.channels,
        budgets: [shell.loader.budget, shell.consumer.budget],
    }
    .finish(
        &name,
        [grid_m.clone(), grid_n.clone()],
        Epilogue {
            side,
            out: shell.channels[consumer.out].clone(),
            function: consumer.epilogue,
            store: stored.store,
            storer: Some(storer.budget),
        },
    )?;
    Ok(TaskFamily {
        index,
        name,
        task_waits,
        signals: stored.signals,
        kind: TaskKind::Gemm(Box::new(gemm)),
        split: None,
    })
}

/// The stream loops of a Task, which whole Tasks and parts have in common.
pub struct Products<'a> {
    pub stream: StreamLoop,
    pub loader: Loader,
    pub channels: &'a [Channel],
    /// Those of the loader and the consumer.
    pub budgets: [RoleBudget; 2],
}

/// What a Task does with its products.
pub struct Epilogue {
    pub side: Vec<TileInput>,
    pub out: Channel,
    pub function: ElementwiseFn,
    pub store: TileTransfer,
    pub storer: Option<RoleBudget>,
}

impl Products<'_> {
    /// Joins both halves of a Task, once the loads of all other channels are taken.
    pub fn finish(
        mut self,
        name: &str,
        grid: [BoundExpr; 2],
        epilogue: Epilogue,
    ) -> Result<GemmTask, CodegenErr> {
        let unsupported =
            |detail: &str| CodegenErr::unsupported(format!("task `@{name}` {detail}"));
        let mut take = |channel| self.loader.take_input(name, self.channels, channel, true);
        let a = take(self.stream.a)?;
        let b = self.stream.b.iter().map(|&channel| take(channel));
        let b = b.collect::<Result<Vec<_>, _>>()?;
        let lhs_map = match self.stream.lhs_map {
            Some((function, channels)) => {
                let factors = channels.into_iter().map(&mut take);
                let factors = factors.collect::<Result<Vec<_>, _>>()?;
                Some(LhsMap { function, factors })
            }
            None => None,
        };
        if !self.loader.loads.is_empty() {
            return Err(unsupported("fills a channel that @consumer never pops"));
        }

        let Epilogue { side, out, .. } = &epilogue;
        let [bm, bk] = a.channel.shape;
        let bn = b[0].channel.shape[1];
        let rhs_dtype = b[0].channel.dtype;
        let is_rhs = |b: &TileInput| b.channel.shape == [bk, bn] && b.channel.dtype == rhs_dtype;
        let is_side = |s: &TileInput| {
            if s.is_per_column() {
                s.channel.shape == [1, bn]
                    && s.load.offsets == [None, Some((TaskCoord::GridColumn, bn))]
            } else if s.is_per_row() {
                s.channel.shape == [1, bm]
            } else {
                s.channel.shape == [bm, bn]
            }
        };
        if !b.iter().all(is_rhs) || !side.iter().all(is_side) || out.shape != [bm, bn] {
            return Err(unsupported("mixes tile shapes or product dtypes"));
        }
        if let Some(map) = &lhs_map {
            let is_factor = |f: &TileInput| {
                f.channel.shape == [1, bk]
                    && f.load.offsets == [None, Some((TaskCoord::StreamStep, bk))]
            };
            if !map.factors.iter().all(is_factor) || map.function.result_dtype() != a.channel.dtype
            {
                return Err(unsupported(
                    "changes the left operand by more than a value per column, or changes its dtype",
                ));
            }
        }
        let (rhs, b) = if rhs_dtype == DType::MXFP4 {
            let stored = b.iter().map(mxfp4::stored_tile).collect::<Option<_>>();
            let stored = stored.ok_or_else(|| {
                unsupported("streams 4-bit weights in tiles that are no multiple of 128 steps")
            })?;
            (RhsFormat::Mxfp4, stored)
        } else if rhs_dtype == a.channel.dtype {
            (RhsFormat::Plain, b)
        } else {
            return Err(unsupported("multiplies operands of two dtypes"));
        };
        let [loader, consumer] = self.budgets;
        Ok(GemmTask {
            grid,
            num_steps: self.stream.num_steps,
            bm,
            bn,
            bk,
            accum_dtype: self.stream.accum_dtype,
            a,
            lhs_map,
            b,
            rhs,
            side: epilogue.side,
            out: epilogue.out,
            row_sums: self.stream.row_sums,
            epilogue: epilogue.function,
            index_reads: self.loader.index_reads,
            step_waits: self.loader.step_waits,
            store: epilogue.store,
            loader,
            consumer,
            storer: epilogue.storer,
        })
    }
}

// =======================================================================
// Channels and Roles
// =======================================================================

/// The shape of a 1D or 2D tile as rows and columns. A 1D tile has one row, like the 1D buffers in
/// [`TileTransfer`].
pub fn matrix_shape(shape: &[i64]) -> Option<[i64; 2]> {
    match *shape {
        [cols] => Some([1, cols]),
        [rows, cols] => Some([rows, cols]),
        _ => None,
    }
}

/// What the body of a warp-specialized Task declares.
pub struct TaskShell {
    pub channels: Vec<Channel>,
    pub loader: Role,
    pub consumer: Role,
    /// The parts of a split Task have none.
    pub storer: Option<Role>,
    /// The Task's scope, with the ends of its channels.
    pub bindings: Bindings,
}

#[derive(Clone, Copy)]
pub struct Role {
    pub op: RoleOp,
    pub budget: RoleBudget,
}

pub fn read_shell(
    ctx: &Context,
    name: &str,
    task: TasksOp,
    mut bindings: Bindings,
) -> Result<TaskShell, CodegenErr> {
    let mut channels = Vec::new();
    let (mut loader, mut consumer, mut storer) = (None, None, None);
    for op in task.get_body_block(ctx).iter(ctx) {
        if let Some(channel) = Operation::get_op::<ChannelOp>(op, ctx) {
            let tx = channel.get_result_tx(ctx);
            bindings.bind(tx, Binding::ChannelTx(channels.len()));
            bindings.bind(
                channel.get_result_rx(ctx),
                Binding::ChannelRx(channels.len()),
            );
            let ty = ChannelTxType::of_value(ctx, tx)
                .map_err(|_| CodegenErr::unsupported("invalid channel tx type"))?;
            let shape = matrix_shape(ty.shape()).ok_or_else(|| {
                CodegenErr::unsupported(format!(
                    "task `@{name}` channel must be 1D or 2D, got rank {}",
                    ty.shape().len()
                ))
            })?;
            channels.push(Channel {
                depth: ty.depth(),
                shape,
                dtype: ty.dtype(),
            });
        } else if let Some(role) = Operation::get_op::<RoleOp>(op, ctx) {
            let config = role
                .get_attr_cfg(ctx)
                .ok_or_else(|| CodegenErr::unsupported("role missing cfg"))?;
            let slot = match config.kind() {
                RoleKind::Loader => &mut loader,
                RoleKind::Consumer => &mut consumer,
                RoleKind::Storer => &mut storer,
            };
            let role = Role {
                op: role,
                budget: RoleBudget::new(config.warps(), config.regs()),
            };
            set_once(slot, role, "role of each kind", name)?;
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            let place = format!("warp-specialized task `@{name}`");
            return Err(unexpected_op(ctx, op, &place));
        }
    }
    let present = |role: Option<Role>, kind: &str| {
        role.ok_or_else(|| CodegenErr::unsupported(format!("task `@{name}` missing @{kind} role")))
    };
    Ok(TaskShell {
        channels,
        loader: present(loader, "loader")?,
        consumer: present(consumer, "consumer")?,
        storer,
        bindings,
    })
}

// =======================================================================
// Loader
// =======================================================================

/// What `@loader` does, in the order of its template: the waits of the Task, the reads that say where
/// tiles are, the stream loop, and then the loads that run once per Task.
#[derive(Default)]
pub struct Loader {
    pub task_waits: Vec<EventRef>,
    index_reads: Vec<IndexRead>,
    step_waits: Vec<EventRef>,
    /// The one load that fills each channel.
    loads: HashMap<usize, Load>,
}

struct Load {
    /// Whether it runs on every stream step, or once per Task.
    per_step: bool,
    transfer: TileTransfer,
}

/// Reads the loader of a whole Task, or of a part of one.
pub fn read_loader(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_bindings: &Bindings,
    is_part: bool,
) -> Result<Loader, CodegenErr> {
    let mut bindings = task_bindings.enter_role(ctx, role);
    let mut loader = Loader::default();
    let mut stream: Option<ForOp> = None;
    for op in role.get_entry_block(ctx).iter(ctx) {
        if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            set_once(&mut stream, for_op, "mkt.for in @loader", task_name)?;
        } else if !Operation::is_op::<RoleEndOp>(op, ctx) {
            let read_index = Operation::get_op::<ReadIndexOp>(op, ctx);
            let is_first = read_index.is_some() || Operation::is_op::<EventWaitOp>(op, ctx);
            if is_first == stream.is_some() {
                return Err(CodegenErr::unsupported(format!(
                    "@loader of `@{task_name}` must wait and read indices before its mkt.for and load once-per-Task tiles after it"
                )));
            }
            if let Some(read) = read_index {
                let index = Binding::Index(loader.index_reads.len());
                loader.index_reads.push(bindings.index_read(ctx, read)?);
                bindings.bind(read.get_result_index(ctx), index);
                continue;
            }
            loader.read_op(ctx, task_name, op, &bindings, false)?;
        }
    }
    let stream = stream.ok_or_else(|| {
        CodegenErr::unsupported(format!("@loader of `@{task_name}` missing mkt.for"))
    })?;
    let body: Vec<Ptr<Operation>> = stream.get_body_block(ctx).iter(ctx).collect();
    // In a part, the step of the whole Task is the one that places the tiles. The verifier has
    // checked that the parts cover all steps, and here any use of the step of the part itself is
    // refused, because nothing knows it.
    let part_steps = body
        .iter()
        .filter_map(|&op| Operation::get_op::<PartStepOp>(op, ctx))
        .filter(|op| bindings.is_part(op.get_operand_part(ctx)));
    let whole_steps: Vec<Value> = part_steps.map(|op| op.get_result_whole_step(ctx)).collect();
    let steps = if is_part && !whole_steps.is_empty() {
        whole_steps
    } else if is_part {
        return Err(CodegenErr::unsupported(format!(
            "@loader of `@{task_name}` does not say which steps of the Task it runs"
        )));
    } else {
        vec![stream.step_coord(ctx)]
    };
    for step in steps {
        bindings.bind(step, Binding::Coord(TaskCoord::StreamStep));
    }
    for op in body {
        if is_part && Operation::is_op::<PartStepOp>(op, ctx) {
            continue;
        }
        if !Operation::is_op::<YieldOp>(op, ctx) {
            loader.read_op(ctx, task_name, op, &bindings, true)?;
        }
    }
    Ok(loader)
}

impl Loader {
    /// The load that fills `channel`.
    pub fn transfer(&self, channel: usize) -> Option<&TileTransfer> {
        self.loads.get(&channel).map(|load| &load.transfer)
    }

    /// Joins a channel with the load that fills it, which must run once per step or once per Task.
    fn take_input(
        &mut self,
        task_name: &str,
        channels: &[Channel],
        channel: usize,
        per_step: bool,
    ) -> Result<TileInput, CodegenErr> {
        let unsupported =
            |detail: &str| CodegenErr::unsupported(format!("task `@{task_name}` {detail}"));
        let load = self
            .loads
            .remove(&channel)
            .ok_or_else(|| unsupported("pops a channel that @loader never fills"))?;
        if load.per_step != per_step {
            return Err(unsupported(
                "loads a channel at a different rate than it pops it",
            ));
        }
        Ok(TileInput {
            channel: channels[channel].clone(),
            load: load.transfer,
        })
    }

    fn read_op(
        &mut self,
        ctx: &Context,
        task_name: &str,
        op: Ptr<Operation>,
        bindings: &Bindings,
        per_step: bool,
    ) -> Result<(), CodegenErr> {
        let unsupported =
            |detail: &str| CodegenErr::unsupported(format!("@loader of `@{task_name}`: {detail}"));
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            let event = bindings.awaited_event(ctx, wait)?;
            if per_step {
                self.step_waits.push(event);
            } else {
                self.task_waits.push(event);
            }
        } else if let Some(load) = Operation::get_op::<LoadAsyncOp>(op, ctx) {
            let channel = load
                .page(ctx)
                .defining_op()
                .and_then(|def| Operation::get_op::<ChannelAcquireOp>(def, ctx))
                .and_then(|acquire| bindings.written_channel(acquire.get_operand_tx(ctx)))
                .ok_or_else(|| unsupported("load_async uses unknown page"))?;
            let transfer = bindings.transfer(
                ctx,
                load.buffer(ctx),
                &load.coord_operands(ctx),
                load.get_attr_offset(ctx),
            )?;
            let load = Load { per_step, transfer };
            if self.loads.insert(channel, load).is_some() {
                return Err(unsupported("more than one load_async per channel"));
            }
        } else if !(Operation::is_op::<ChannelAcquireOp>(op, ctx)
            || Operation::is_op::<ChannelPushAsyncOp>(op, ctx))
        {
            return Err(unexpected_op(
                ctx,
                op,
                &format!("@loader of `@{task_name}`"),
            ));
        }
        Ok(())
    }
}

// =======================================================================
// Storer
// =======================================================================

struct Storer {
    store: TileTransfer,
    signals: Vec<EventRef>,
}

fn read_storer(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_bindings: &Bindings,
    out_channel: usize,
) -> Result<Storer, CodegenErr> {
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("@storer of `@{task_name}` {detail}"));
    let bindings = task_bindings.enter_role(ctx, role);
    let mut store: Option<TileTransfer> = None;
    let mut signals = Vec::new();
    for op in role.get_entry_block(ctx).iter(ctx) {
        if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx) {
            let channel = bindings.read_channel(pop.get_operand_rx(ctx));
            if channel.is_some_and(|c| c != out_channel) {
                return Err(unsupported("pops unexpected channel"));
            }
        } else if let Some(op) = Operation::get_op::<StoreAsyncOp>(op, ctx) {
            let transfer = bindings.transfer(
                ctx,
                op.buffer(ctx),
                &op.coord_operands(ctx),
                op.get_attr_offset(ctx),
            )?;
            set_once(&mut store, transfer, "store_async", task_name)?;
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.signalled_event(ctx, signal)?);
        } else if !(Operation::is_op::<WaitOp>(op, ctx)
            || Operation::is_op::<ChannelReleaseOp>(op, ctx)
            || Operation::is_op::<RoleEndOp>(op, ctx))
        {
            let place = format!("@storer of `@{task_name}`");
            return Err(unexpected_op(ctx, op, &place));
        }
    }
    Ok(Storer {
        store: store.ok_or_else(|| unsupported("missing store_async"))?,
        signals,
    })
}
