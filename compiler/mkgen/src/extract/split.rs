//! Reads the two `mkt.tasks` that [`split_reductions`](mod@dialect_mkt::passes::split_reductions) makes
//! of one: the parts, which have a third grid axis, and the merges right after them. Both name the one
//! that they were `split_from`.
//!
//! The plan has a single family for both, whose kernel template fixes everything about the way in
//! which partial results travel. So most of this file checks that the IR says the same: where each
//! partial result is, that the merge adds the parts to its accumulators one by one, and which Event
//! announces them.

use common::{DType, Dim, TypeExt};
use dialect_mkt::{
    ArgmaxMergeOp, ArgmaxPartOp, AttentionMergeOp, AttentionPartOp, BoundExpr, DimTileOffset,
    EventSignalOp, EventWaitOp, ForOp, LoadTileOp, RoleEndOp, StoreTileOp, TasksOp, TileAddOp,
    TileOffsetAttr, TileType, TileZeroOp, YieldOp, is_task_structured, is_tile_math,
};
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use super::{
    bindings::{Binding, Bindings},
    consumer::{
        Carried, ConsumerBody, StreamLoop, TileScope, axis_of_1d, define_accums, define_input_tile,
        define_tile_math, read_consumer_loop,
    },
    gemm::{Epilogue, Products, matrix_shape, read_loader, read_shell},
    set_once,
    structured::attention_inputs,
    unexpected_op,
};
use crate::{
    CodegenErr,
    elementwise::ElementwiseFn,
    plan::{
        ArgmaxTask, AttentionTask, Buffer, BufferId, Channel, EventFamily, EventRef, GemmTask,
        Split, TaskCoord, TaskFamily, TaskKind, TileInput, TileTransfer,
    },
};

/// The two `mkt.tasks` of a split family, and what the graph declares before them.
pub struct SplitTasks<'a> {
    pub parts: TasksOp,
    pub merge: TasksOp,
    /// The scope of `mkt.graph`.
    pub outer: &'a Bindings,
    pub external: &'a [Buffer],
    pub internal: &'a [Buffer],
    pub events: &'a [EventFamily],
}

impl SplitTasks<'_> {
    /// Reads both as the family with this index.
    pub fn read(&self, ctx: &Context, index: usize) -> Result<TaskFamily, CodegenErr> {
        let [whole, whole_of_merge] = [self.parts, self.merge].map(|tasks| split_from(ctx, tasks));
        let name = whole.as_deref().unwrap_or_default();
        if whole_of_merge != whole {
            return Err(unsupported(name, "must be followed by its merge"));
        }
        let grid = |tasks: TasksOp| {
            let grid = tasks.get_attr_grid(ctx);
            grid.expect("verified TasksOp has grid").bounds().to_vec()
        };
        let parts_grid = grid(self.parts);
        let [m, n, BoundExpr::Static(num_parts)] = &parts_grid[..] else {
            return Err(unsupported(name, "must have a static number of parts"));
        };
        let num_parts = *num_parts;
        if grid(self.merge) != [m.clone(), n.clone()] {
            return Err(unsupported(name, "needs one merge per Task"));
        }

        let coords = [
            Binding::Coord(TaskCoord::GridRow),
            Binding::Coord(TaskCoord::GridColumn),
            Binding::Part,
        ];
        let parts = self.outer.enter_task(ctx, self.parts, &coords, name)?;
        let merge = self.outer.enter_task(ctx, self.merge, &coords[..2], name)?;
        let grid = [m.clone(), n.clone()];
        let is_structured = [self.parts, self.merge].map(|tasks| is_task_structured(ctx, tasks));
        let halves = match is_structured {
            [true, true] => {
                let has_argmax = self
                    .parts
                    .get_body_block(ctx)
                    .iter(ctx)
                    .any(|op| Operation::is_op::<ArgmaxPartOp>(op, ctx));
                if has_argmax {
                    self.read_argmax(ctx, name, grid, &parts, &merge)?
                } else {
                    self.read_attention(ctx, name, grid, &parts, &merge)?
                }
            }
            [false, false] => self.read_gemm(ctx, name, grid, num_parts, parts, merge)?,
            _ => return Err(unsupported(name, "mixes the parts of one op with another")),
        };
        halves.join(index, name, num_parts, self.events)
    }

    fn buffer(&self, id: BufferId) -> &Buffer {
        match id {
            BufferId::External(i) => &self.external[i],
            BufferId::Internal(i) => &self.internal[i],
        }
    }
}

/// The name of the Tasks that `tasks` is one half of.
fn split_from(ctx: &Context, tasks: TasksOp) -> Option<String> {
    let name = tasks.get_attr_split_from(ctx)?;
    Some(name.as_ref().to_string())
}

fn unsupported(name: &str, detail: &str) -> CodegenErr {
    CodegenErr::unsupported(format!("split task `@{name}` {detail}"))
}

// =======================================================================
// Joining the Halves
// =======================================================================

/// What the parts and the merges do, before their Events are matched.
struct Halves {
    grid: [BoundExpr; 2],
    kind: TaskKind,
    partials: Vec<BufferId>,
    part_waits: Vec<EventRef>,
    part_signals: Vec<EventRef>,
    merge_waits: Vec<EventRef>,
    merge_signals: Vec<EventRef>,
}

impl Halves {
    fn join(
        self,
        index: usize,
        name: &str,
        num_parts: i64,
        events: &[EventFamily],
    ) -> Result<TaskFamily, CodegenErr> {
        let [finished] = &self.part_signals[..] else {
            return Err(unsupported(name, "needs parts that signal one Event"));
        };
        // The template counts the parts of Task `(i, j)` in the counter `i * n + j`.
        let [m, n] = &self.grid;
        let of_own_task = [
            Some((TaskCoord::GridRow, 1)),
            Some((TaskCoord::GridColumn, 1)),
            None,
        ];
        let bounds = [m.clone(), n.clone(), BoundExpr::Static(1)];
        if finished.coords != of_own_task || events[finished.family].bounds != bounds {
            return Err(unsupported(name, "needs one Event per Task for its parts"));
        }
        let mut others = self.merge_waits.iter().filter(|&wait| wait != finished);
        // A merge starts after all parts of its Task, and each of them has already waited for the
        // Events of the Task. So the merge need not wait for them again. This holds for no other
        // Event.
        if !self.merge_waits.contains(finished)
            || others.any(|wait| !self.part_waits.contains(wait))
        {
            return Err(unsupported(
                name,
                "has a merge that waits for something else than its parts",
            ));
        }
        Ok(TaskFamily {
            index,
            name: name.to_string(),
            task_waits: self.part_waits,
            signals: self.merge_signals,
            kind: self.kind,
            split: Some(Split {
                num_parts,
                partials: self.partials,
                finished_parts: finished.family,
            }),
        })
    }
}

// =======================================================================
// Attention
// =======================================================================

impl SplitTasks<'_> {
    fn read_attention(
        &self,
        ctx: &Context,
        name: &str,
        grid: [BoundExpr; 2],
        parts: &Bindings,
        merge: &Bindings,
    ) -> Result<Halves, CodegenErr> {
        let (part_waits, part_op, part_signals) =
            read_structured::<AttentionPartOp>(ctx, name, self.parts, parts)?;
        let (merge_waits, merge_op, merge_signals) =
            read_structured::<AttentionMergeOp>(ctx, name, self.merge, merge)?;

        let own_head = |bindings: &Bindings, row, head| {
            bindings.coord(row) == Ok(TaskCoord::GridRow)
                && bindings.coord(head) == Ok(TaskCoord::GridColumn)
        };
        let (row, head) = (part_op.b_coord(ctx), part_op.hkv_coord(ctx));
        let (merge_row, merge_head) = (
            merge_op.get_operand_b_coord(ctx),
            merge_op.get_operand_hkv_coord(ctx),
        );
        if !own_head(parts, row, head)
            || !own_head(merge, merge_row, merge_head)
            || !parts.is_part(part_op.part_coord(ctx))
        {
            return Err(unsupported(name, "must run one KV head per Task"));
        }
        let partials = parts.buffer(part_op.partials(ctx))?;
        let config = part_op.config(ctx);
        if merge.buffer(merge_op.get_operand_partials(ctx))? != partials
            || merge_op.config(ctx) != config
        {
            return Err(unsupported(name, "merges something else than its parts"));
        }
        Ok(Halves {
            kind: TaskKind::Attention(AttentionTask {
                grid_m: grid[0].clone(),
                tile_m: 1,
                config,
                inputs: attention_inputs(parts, &part_op.inputs(ctx))?,
                out: merge.buffer(merge_op.get_operand_out(ctx))?,
            }),
            grid,
            partials: vec![partials],
            part_waits,
            part_signals,
            merge_waits,
            merge_signals,
        })
    }

    fn read_argmax(
        &self,
        ctx: &Context,
        name: &str,
        grid: [BoundExpr; 2],
        parts: &Bindings,
        merge: &Bindings,
    ) -> Result<Halves, CodegenErr> {
        if grid[1] != BoundExpr::Static(1) {
            return Err(unsupported(name, "must have grid column bound 1"));
        }
        let (part_waits, part_op, part_signals) =
            read_structured::<ArgmaxPartOp>(ctx, name, self.parts, parts)?;
        let (merge_waits, merge_op, merge_signals) =
            read_structured::<ArgmaxMergeOp>(ctx, name, self.merge, merge)?;

        if parts.coord(part_op.get_operand_b_coord(ctx)) != Ok(TaskCoord::GridRow)
            || !parts.is_part(part_op.get_operand_part_coord(ctx))
            || merge.coord(merge_op.get_operand_b_coord(ctx)) != Ok(TaskCoord::GridRow)
        {
            return Err(unsupported(name, "must run one row per Task"));
        }
        let partial_vals = parts.buffer(part_op.get_operand_partial_vals(ctx))?;
        let partial_idxs = parts.buffer(part_op.get_operand_partial_idxs(ctx))?;
        if merge.buffer(merge_op.get_operand_partial_vals(ctx))? != partial_vals
            || merge.buffer(merge_op.get_operand_partial_idxs(ctx))? != partial_idxs
        {
            return Err(unsupported(name, "merges something else than its parts"));
        }
        Ok(Halves {
            kind: TaskKind::Argmax(ArgmaxTask {
                grid_m: grid[0].clone(),
                tile_m: 1,
                logits: parts.buffer(part_op.get_operand_logits(ctx))?,
                out: merge.buffer(merge_op.get_operand_out(ctx))?,
            }),
            grid,
            partials: vec![partial_vals, partial_idxs],
            part_waits,
            part_signals,
            merge_waits,
            merge_signals,
        })
    }
}

/// The waits, the only other op and the signals of `tasks`.
fn read_structured<O: Op + Clone>(
    ctx: &Context,
    name: &str,
    tasks: TasksOp,
    bindings: &Bindings,
) -> Result<(Vec<EventRef>, O, Vec<EventRef>), CodegenErr> {
    let (mut waits, mut signals, mut structured) = (Vec::new(), Vec::new(), None);
    for op in tasks.get_body_block(ctx).iter(ctx) {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            waits.push(bindings.awaited_event(ctx, wait)?);
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.signalled_event(ctx, signal)?);
        } else if let Some(op) = Operation::get_op::<O>(op, ctx) {
            set_once(&mut structured, op, "structured op", name)?;
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            return Err(unexpected_op(ctx, op, &format!("split task `@{name}`")));
        }
    }
    let structured = structured.ok_or_else(|| unsupported(name, "has no structured op"))?;
    Ok((waits, structured, signals))
}

// =======================================================================
// Matrix Products: Parts
// =======================================================================

/// The tiles in which partial results travel.
struct PartialTiles<'a> {
    name: &'a str,
    /// Rows and columns of the tile of a Task.
    tile: [i64; 2],
}

impl PartialTiles<'_> {
    /// The buffer of an accumulator, if its tile is where the kernel template puts it: `[part,
    /// c0 * bm, c1 * bn]` for a product and `[part, c0, c1, all]` for a row sum.
    fn buffer(
        &self,
        bindings: &Bindings,
        carried: Carried,
        buffer: Value,
        coords: &[Value],
        offset: Option<TileOffsetAttr>,
    ) -> Result<BufferId, CodegenErr> {
        let offset = offset.expect("a verified transfer has an offset");
        let [bm, bn] = self.tile;
        let is_index = |entry: DimTileOffset, wanted: TaskCoord| match entry {
            DimTileOffset::Index { arg_idx } => bindings.coord(coords[arg_idx]) == Ok(wanted),
            _ => false,
        };
        let is_scaled = |entry: DimTileOffset, wanted: TaskCoord, by: i64| match entry {
            DimTileOffset::Scaled { arg_idx, stride } => {
                stride == by && bindings.coord(coords[arg_idx]) == Ok(wanted)
            }
            _ => false,
        };
        let is_part = |entry: DimTileOffset| match entry {
            DimTileOffset::Index { arg_idx } => bindings.is_part(coords[arg_idx]),
            _ => false,
        };
        let is_expected = match (carried, offset.entries()) {
            (Carried::Product(_), &[part, row, col]) => {
                is_part(part)
                    && is_scaled(row, TaskCoord::GridRow, bm)
                    && is_scaled(col, TaskCoord::GridColumn, bn)
            }
            (Carried::RowSum(_), &[part, row, col, all]) => {
                is_part(part)
                    && is_index(row, TaskCoord::GridRow)
                    && is_index(col, TaskCoord::GridColumn)
                    && all == DimTileOffset::All
            }
            _ => false,
        };
        if !is_expected {
            let detail = "has a partial result at an unexpected place";
            return Err(unsupported(self.name, detail));
        }
        bindings.buffer(buffer)
    }
}

impl SplitTasks<'_> {
    fn read_gemm(
        &self,
        ctx: &Context,
        name: &str,
        grid: [BoundExpr; 2],
        num_parts: i64,
        parts: Bindings,
        merge: Bindings,
    ) -> Result<Halves, CodegenErr> {
        let shell = read_shell(ctx, name, self.parts, parts)?;
        if shell.storer.is_some() {
            return Err(unsupported(name, "has parts with a storer"));
        }
        let mut loader = read_loader(ctx, name, shell.loader.op, &shell.bindings, true)?;
        let consumer_bindings = shell.bindings.enter_role(ctx, shell.consumer.op);
        let ConsumerBody {
            mut stream,
            for_op,
            around_loop,
        } = read_consumer_loop(ctx, name, shell.consumer.op, &consumer_bindings)?;
        // Every part runs the same number of steps. The plan has that of the whole Task.
        let BoundExpr::Static(steps_per_part) = stream.num_steps else {
            return Err(unsupported(name, "needs parts with a static stream loop"));
        };
        stream.num_steps = BoundExpr::Static(steps_per_part * num_parts);
        let rows = shell.channels[stream.a].shape[0];
        let cols = shell.channels[stream.b[0]].shape[1];
        let tiles = PartialTiles {
            name,
            tile: [rows, cols],
        };

        let mut partials: Vec<Option<BufferId>> = vec![None; stream.num_accums()];
        let mut part_signals = Vec::new();
        for op in around_loop {
            if let Some(store) = Operation::get_op::<StoreTileOp>(op, ctx) {
                let stored = store.tile(ctx);
                let accum = for_op
                    .get_operation()
                    .deref(ctx)
                    .results()
                    .position(|v| v == stored);
                let carried = accum.map(|at| stream.carried[at]);
                let carried = carried
                    .ok_or_else(|| unsupported(name, "has a part that stores a changed sum"))?;
                let buffer = tiles.buffer(
                    &consumer_bindings,
                    carried,
                    store.buffer(ctx),
                    &store.coord_operands(ctx),
                    store.get_attr_offset(ctx),
                )?;
                let slot = &mut partials[stream.input(carried)];
                set_once(slot, buffer, "store of one partial result", name)?;
            } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
                part_signals.push(consumer_bindings.signalled_event(ctx, signal)?);
            } else if !Operation::is_op::<RoleEndOp>(op, ctx) {
                return Err(unexpected_op(ctx, op, &format!("the parts of `@{name}`")));
            }
        }
        let partials = partials
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| unsupported(name, "has a sum that its parts do not store"))?;

        let part_waits = std::mem::take(&mut loader.task_waits);
        let merged = read_merge(ctx, self.merge, merge, &tiles, &stream, &partials)?;
        let products = Products {
            stream,
            loader,
            channels: &shell.channels,
            budgets: [shell.loader.budget, shell.consumer.budget],
        };
        let gemm = products.finish(name, grid.clone(), merged.epilogue)?;
        self.check_layout(name, &gemm, &partials)?;
        Ok(Halves {
            grid,
            kind: TaskKind::Gemm(Box::new(gemm)),
            partials,
            part_waits,
            part_signals,
            merge_waits: merged.waits,
            merge_signals: merged.signals,
        })
    }

    /// Checks that the tiles of the epilogue are those of the Task, and that the partial products
    /// have the size of the result: the template computes one offset for all of them.
    fn check_layout(
        &self,
        name: &str,
        t: &GemmTask,
        partials: &[BufferId],
    ) -> Result<(), CodegenErr> {
        let own_tile = [
            Some((TaskCoord::GridRow, t.bm)),
            Some((TaskCoord::GridColumn, t.bn)),
        ];
        let sides = t.side.iter();
        let result = &self.buffer(t.store.buffer).shape;
        let has_size = |id: BufferId, size: &[Dim]| self.buffer(id).shape.ends_with(size);
        let is_epilogue_tile = |transfer: &TileTransfer| {
            transfer.offsets == own_tile && has_size(transfer.buffer, result)
        };
        // `Products::finish` has checked where the tiles with a value per column are.
        let sides = sides
            .filter(|side| !side.is_per_column())
            .map(|side| &side.load);
        let products = &partials[..t.b.len()];
        if !sides.chain([&t.store]).all(is_epilogue_tile)
            || !products.iter().all(|&id| has_size(id, result))
        {
            return Err(unsupported(name, "mixes buffers of different sizes"));
        }
        Ok(())
    }
}

// =======================================================================
// Matrix Products: Merges
// =======================================================================

struct Merge {
    waits: Vec<EventRef>,
    signals: Vec<EventRef>,
    epilogue: Epilogue,
}

/// Reads the merge, which must add `partials` to zeros in the order of the parts and then run the
/// epilogue on plain loads and stores.
fn read_merge(
    ctx: &Context,
    tasks: TasksOp,
    mut bindings: Bindings,
    tiles: &PartialTiles,
    stream: &StreamLoop,
    partials: &[BufferId],
) -> Result<Merge, CodegenErr> {
    let name = tiles.name;
    let (mut waits, mut signals) = (Vec::new(), Vec::new());
    let mut zeros: Vec<Value> = Vec::new();
    let mut sums: Option<ForOp> = None;
    let mut scope = TileScope::default();
    let mut side: Vec<TileInput> = Vec::new();
    let mut stored: Option<(TileTransfer, ElementwiseFn, DType)> = None;
    for op in tasks.get_body_block(ctx).iter(ctx) {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            waits.push(bindings.awaited_event(ctx, wait)?);
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.signalled_event(ctx, signal)?);
        } else if let Some(zero) = Operation::get_op::<TileZeroOp>(op, ctx) {
            zeros.push(zero.get_result_res(ctx));
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            let loop_ref = for_op.get_operation().deref(ctx);
            if loop_ref.operands().any(|init| !zeros.contains(&init)) {
                return Err(unsupported(name, "must add its parts to zero"));
            }
            bindings.bind(for_op.step_coord(ctx), Binding::Part);
            check_sums(ctx, for_op, &bindings, tiles, stream, partials)?;
            define_accums(ctx, &mut scope, stream, for_op);
            set_once(&mut sums, for_op, "loop over its parts", name)?;
        } else if let Some(load) = Operation::get_op::<LoadTileOp>(op, ctx) {
            let tile = load.get_result_tile(ctx);
            let input = stream.num_accums() + side.len();
            let transfer = bindings.transfer(
                ctx,
                load.buffer(ctx),
                &load.coord_operands(ctx),
                load.get_attr_offset(ctx),
            )?;
            define_input_tile(ctx, &mut scope, tile, input, axis_of_1d(&transfer))
                .ok_or_else(|| unsupported(name, "loads something else than a tile"))?;
            side.push(TileInput {
                channel: channel_without_pages(ctx, name, tile)?,
                load: transfer,
            });
        } else if let Some(store) = Operation::get_op::<StoreTileOp>(op, ctx) {
            let tile = store.tile(ctx);
            let function = scope
                .function(tile)
                .ok_or_else(|| unsupported(name, "stores an unknown tile"))?;
            let transfer = bindings.transfer(
                ctx,
                store.buffer(ctx),
                &store.coord_operands(ctx),
                store.get_attr_offset(ctx),
            )?;
            let dtype = channel_without_pages(ctx, name, tile)?.dtype;
            set_once(&mut stored, (transfer, function, dtype), "result", name)?;
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                let opid = Operation::get_opid(op, ctx);
                unsupported(
                    name,
                    &format!("has a merge where `{opid}` is not elementwise"),
                )
            })?;
        } else if !Operation::is_op::<YieldOp>(op, ctx) {
            return Err(unexpected_op(ctx, op, &format!("the merge of `@{name}`")));
        }
    }
    let (store, function, dtype) = stored.ok_or_else(|| unsupported(name, "stores no result"))?;
    Ok(Merge {
        waits,
        signals,
        epilogue: Epilogue {
            side,
            out: Channel {
                depth: 0,
                shape: tiles.tile,
                dtype,
            },
            function,
            store,
            storer: None,
        },
    })
}

/// Checks that step `s` of the merge's loop adds the result of part `s` to every accumulator.
fn check_sums(
    ctx: &Context,
    for_op: ForOp,
    bindings: &Bindings,
    tiles: &PartialTiles,
    stream: &StreamLoop,
    partials: &[BufferId],
) -> Result<(), CodegenErr> {
    let unexpected = || unsupported(tiles.name, "has a merge that does not just add its parts");
    let body = for_op.get_body_block(ctx);
    let accums: Vec<Value> = body.deref(ctx).arguments().skip(1).collect();
    let ops: Vec<Ptr<Operation>> = body.iter(ctx).collect();
    let is_known = |op: &Ptr<Operation>| {
        Operation::is_op::<LoadTileOp>(*op, ctx)
            || Operation::is_op::<TileAddOp>(*op, ctx)
            || Operation::is_op::<YieldOp>(*op, ctx)
    };
    let last = ops.last().ok_or_else(unexpected)?.deref(ctx);
    if accums.len() != stream.num_accums() || !ops.iter().all(is_known) {
        return Err(unexpected());
    }
    for ((sum, &accum), &carried) in last.operands().zip(&accums).zip(&stream.carried) {
        let add = sum.defining_op();
        let add = add.and_then(|op| Operation::get_op::<TileAddOp>(op, ctx));
        let add = add.ok_or_else(unexpected)?;
        let load = add.get_operand_rhs(ctx).defining_op();
        let load = load.and_then(|op| Operation::get_op::<LoadTileOp>(op, ctx));
        let load = load.ok_or_else(unexpected)?;
        let buffer = tiles.buffer(
            bindings,
            carried,
            load.buffer(ctx),
            &load.coord_operands(ctx),
            load.get_attr_offset(ctx),
        )?;
        if add.get_operand_lhs(ctx) != accum || buffer != partials[stream.input(carried)] {
            return Err(unexpected());
        }
    }
    Ok(())
}

/// The shape and dtype of `tile` as a channel of depth 0, because the merge moves it without SMEM.
fn channel_without_pages(ctx: &Context, name: &str, tile: Value) -> Result<Channel, CodegenErr> {
    let ty = TileType::of_value(ctx, tile)
        .map_err(|_| unsupported(name, "moves something else than a tile"))?;
    let shape = matrix_shape(ty.shape())
        .ok_or_else(|| unsupported(name, "moves a tile that is neither 1D nor 2D"))?;
    Ok(Channel {
        depth: 0,
        shape,
        dtype: ty.dtype(),
    })
}
