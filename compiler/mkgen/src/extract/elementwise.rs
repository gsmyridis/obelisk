//! Reads a Task without a matrix product: loads, sums over a streamed axis, elementwise math and one
//! store. It has no roles, because it has nothing to overlap.
//!
//! The plan describes the result element by element, so tiles matter only as far as they say which
//! element of a buffer belongs to which element of the result.

use common::{Combiner, DType, Dim, TypeExt};
use dialect_mkt::{
    BoundExpr, DimTileOffset, EventSignalOp, EventWaitOp, ForOp, HbmBufferType, LoadTileOp,
    StoreTileOp, TasksOp, TileBroadcastOp, TileOffsetAttr, TileReduceOp, TileZeroOp, YieldOp,
    is_tile_math,
};
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use super::{
    bindings::{Binding, Bindings},
    consumer::{TileScope, define_input_tile, define_tile_math},
    set_once, unexpected_op,
};
use crate::{
    CodegenErr,
    elementwise::ElementwiseFn,
    plan::{ElementAxis, ElementInput, ElementwiseTask, TaskCoord, TaskFamily, TaskKind},
};

pub fn read_task(
    ctx: &Context,
    index: usize,
    name: String,
    task: TasksOp,
    grid: &[BoundExpr],
    mut bindings: Bindings,
) -> Result<TaskFamily, CodegenErr> {
    let unsupported = |detail: &str| CodegenErr::unsupported(format!("task `@{name}` {detail}"));
    let [grid_m, grid_n] = grid else {
        return Err(unsupported("must have a 2D grid"));
    };
    let ops: Vec<Ptr<Operation>> = task.get_body_block(ctx).iter(ctx).collect();
    // The tile of the result says what one step of each grid coordinate is, so it is read first.
    let mut store: Option<StoreTileOp> = None;
    for &op in &ops {
        if let Some(op) = Operation::get_op::<StoreTileOp>(op, ctx) {
            set_once(&mut store, op, "store_tile", &name)?;
        }
    }
    let store = store.ok_or_else(|| unsupported("stores no tile"))?;
    let [bm, bn] = result_tile(ctx, &bindings, store)
        .ok_or_else(|| unsupported("must store the tile `[m, n]` of a matrix"))?;
    let mut tiles = Tiles {
        name: &name,
        tile: [bm, bn],
        step: None,
    };

    let (mut task_waits, mut signals) = (Vec::new(), Vec::new());
    let mut zeros: Vec<Value> = Vec::new();
    let mut sums: Option<Sums> = None;
    let mut inputs: Vec<ElementInput> = Vec::new();
    // The sums come first among the inputs of the epilogue, so their number has to be known.
    let num_sums = ops
        .iter()
        .find_map(|&op| Operation::get_op::<ForOp>(op, ctx))
        .map_or(0, |op| op.get_operation().deref(ctx).get_num_results());
    let mut scope = TileScope::default();
    for op in ops {
        if let Some(wait) = Operation::get_op::<EventWaitOp>(op, ctx) {
            task_waits.push(bindings.awaited_event(ctx, wait)?);
        } else if let Some(signal) = Operation::get_op::<EventSignalOp>(op, ctx) {
            signals.push(bindings.signalled_event(ctx, signal)?);
        } else if let Some(zero) = Operation::get_op::<TileZeroOp>(op, ctx) {
            zeros.push(zero.get_result_res(ctx));
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            let loop_ref = for_op.get_operation().deref(ctx);
            if loop_ref.operands().any(|init| !zeros.contains(&init)) {
                return Err(unsupported("must start its sums from mkt.tile_zero"));
            }
            for (i, sum) in loop_ref.results().enumerate() {
                define_input_tile(ctx, &mut scope, sum, i, 0)
                    .ok_or_else(|| unsupported("sums something else than tiles"))?;
            }
            bindings.bind(
                for_op.step_coord(ctx),
                Binding::Coord(TaskCoord::StreamStep),
            );
            let read = tiles.read_sums(ctx, for_op, &bindings)?;
            set_once(&mut sums, read, "mkt.for", &name)?;
        } else if let Some(load) = Operation::get_op::<LoadTileOp>(op, ctx) {
            let input = tiles.read_load(ctx, load, &bindings)?;
            use ElementAxis::{Column, Row};
            let axis = match input.axes[..] {
                [Row] => 0,
                [Column] | [Row, Column] => 1,
                _ => return Err(unsupported("loads a transposed tile")),
            };
            let position = num_sums + inputs.len();
            define_input_tile(ctx, &mut scope, load.get_result_tile(ctx), position, axis)
                .ok_or_else(|| unsupported("loads something else than a tile"))?;
            inputs.push(input);
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                let opid = Operation::get_opid(op, ctx);
                unsupported(&format!("has `{opid}`, which is not elementwise"))
            })?;
        } else if !(Operation::is_op::<StoreTileOp>(op, ctx)
            || Operation::is_op::<YieldOp>(op, ctx))
        {
            return Err(unexpected_op(ctx, op, &format!("task `@{name}`")));
        }
    }
    let epilogue = scope
        .function(store.tile(ctx))
        .ok_or_else(|| unsupported("stores an unknown tile"))?;
    let out = bindings.buffer(store.buffer(ctx))?;
    let sums = sums.unwrap_or_default();
    Ok(TaskFamily {
        index,
        task_waits,
        signals,
        kind: TaskKind::Elementwise(ElementwiseTask {
            grid: [grid_m.clone(), grid_n.clone()],
            bm,
            bn,
            num_summed: sums.len,
            summed: sums.inputs,
            sums: sums.functions,
            inputs,
            epilogue,
            out,
        }),
        split: None,
        name,
    })
}

/// The size of the tile that `store` writes, if it is that of the Task's own rows and columns.
fn result_tile(ctx: &Context, bindings: &Bindings, store: StoreTileOp) -> Option<[i64; 2]> {
    let offset = store.get_attr_offset(ctx)?;
    let coords = store.coord_operands(ctx);
    let &[
        DimTileOffset::Scaled {
            arg_idx: row,
            stride: bm,
        },
        DimTileOffset::Scaled {
            arg_idx: col,
            stride: bn,
        },
    ] = offset.entries()
    else {
        return None;
    };
    (bindings.coord(coords[row]) == Ok(TaskCoord::GridRow)
        && bindings.coord(coords[col]) == Ok(TaskCoord::GridColumn))
    .then_some([bm, bn])
}

/// The sums over the streamed axis.
#[derive(Default)]
struct Sums {
    len: i64,
    inputs: Vec<ElementInput>,
    functions: Vec<ElementwiseFn>,
}

/// What is known about the tiles of a Task while it is read.
struct Tiles<'a> {
    name: &'a str,
    /// Rows and columns of the tile of the result.
    tile: [i64; 2],
    /// Positions along the streamed axis per step, once a load has said how many.
    step: Option<i64>,
}

impl Tiles<'_> {
    fn unsupported(&self, detail: &str) -> CodegenErr {
        CodegenErr::unsupported(format!("task `@{}` {detail}", self.name))
    }

    fn read_load(
        &mut self,
        ctx: &Context,
        load: LoadTileOp,
        bindings: &Bindings,
    ) -> Result<ElementInput, CodegenErr> {
        let coords = load.coord_operands(ctx);
        let offset: Option<TileOffsetAttr> = load.get_attr_offset(ctx);
        let offset = offset.expect("a verified transfer has an offset");
        let [bm, bn] = self.tile;
        let axes = offset.entries().iter().map(|&entry| {
            let DimTileOffset::Scaled { arg_idx, stride } = entry else {
                return Err(self.unsupported("loads a tile that does not follow the result"));
            };
            match bindings.coord(coords[arg_idx])? {
                TaskCoord::GridRow if stride == bm => Ok(ElementAxis::Row),
                TaskCoord::GridColumn if stride == bn => Ok(ElementAxis::Column),
                TaskCoord::StreamStep if self.step.is_none_or(|step| step == stride) => {
                    Ok(ElementAxis::Summed)
                }
                _ => Err(self.unsupported("loads tiles of different sizes")),
            }
        });
        let axes = axes.collect::<Result<Vec<_>, _>>()?;
        Ok(ElementInput {
            buffer: bindings.buffer(load.buffer(ctx))?,
            axes,
        })
    }

    fn read_sums(
        &mut self,
        ctx: &Context,
        for_op: ForOp,
        bindings: &Bindings,
    ) -> Result<Sums, CodegenErr> {
        let body = for_op.get_body_block(ctx);
        let accums: Vec<Value> = body.deref(ctx).arguments().skip(1).collect();
        let mut scope = TileScope::default();
        let mut inputs = Vec::new();
        let mut len: Option<i64> = None;
        let mut summed_axis: Option<usize> = None;
        let mut functions: Vec<Option<ElementwiseFn>> = vec![None; accums.len()];
        let mut results: Vec<Option<Value>> = vec![None; accums.len()];
        for op in body.iter(ctx) {
            if let Some(load) = Operation::get_op::<LoadTileOp>(op, ctx) {
                let input = self.read_load(ctx, load, bindings)?;
                // All tiles of the loop have the same axes, the last one read as a whole vector, so
                // that elementwise math on them needs no broadcast.
                use ElementAxis::{Column, Row, Summed};
                let axis = match input.axes[..] {
                    [Summed, Row, Column] => 0,
                    [Row, Summed, Column] => 1,
                    _ => return Err(self.unsupported("sums a tile that is not 3D")),
                };
                let ty = HbmBufferType::of_value(ctx, load.buffer(ctx))
                    .expect("a verified load reads a buffer");
                let Dim::Static(extent) = ty.shape()[axis] else {
                    return Err(self.unsupported("sums over a symbolic axis"));
                };
                if *len.get_or_insert(extent) != extent || *summed_axis.get_or_insert(axis) != axis
                {
                    return Err(self.unsupported("sums tiles of different shapes"));
                }
                let tile = load.get_result_tile(ctx);
                define_input_tile(ctx, &mut scope, tile, inputs.len(), 0)
                    .ok_or_else(|| self.unsupported("loads something else than a tile"))?;
                inputs.push(input);
            } else if let Some(sum) = Operation::get_op::<TileReduceOp>(op, ctx) {
                let Combiner::Add = sum.combiner(ctx);
                let accum = sum.get_operand_accum(ctx);
                let at = accums.iter().position(|&a| a == accum);
                let function = scope.function(sum.get_operand_input(ctx));
                let (Some(at), Some(function)) = (at, function) else {
                    return Err(self.unsupported("sums an unknown tile"));
                };
                if summed_axis.is_none_or(|axis| sum.dims(ctx) != [axis])
                    || function.result_dtype() != DType::F32
                {
                    return Err(self.unsupported("must sum f32 over the streamed axis"));
                }
                set_once(
                    &mut functions[at],
                    function,
                    "sum per accumulator",
                    self.name,
                )?;
                results[at] = Some(sum.get_result_res(ctx));
            } else if Operation::is_op::<YieldOp>(op, ctx) {
                if !op
                    .deref(ctx)
                    .operands()
                    .map(Some)
                    .eq(results.iter().copied())
                {
                    return Err(self.unsupported("must carry on every sum"));
                }
            } else if is_tile_math(ctx, op) && !Operation::is_op::<TileBroadcastOp>(op, ctx) {
                define_tile_math(ctx, &mut scope, op)
                    .ok_or_else(|| self.unsupported("sums something that is not elementwise"))?;
            } else {
                let place = format!("the loop of task `@{}`", self.name);
                return Err(unexpected_op(ctx, op, &place));
            }
        }
        let functions = functions.into_iter().collect::<Option<Vec<_>>>();
        let (Some(functions), Some(len)) = (functions, len) else {
            return Err(self.unsupported("has a loop that sums nothing"));
        };
        Ok(Sums {
            len,
            inputs,
            functions,
        })
    }
}
