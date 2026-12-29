//! Reads the `@consumer` role of a GEMM Task, which must have the shape that
//! [`GemmTask`](crate::plan::GemmTask) documents: a stream loop that accumulates products and
//! row sums, then an elementwise epilogue.

use std::collections::HashMap;

use common::{Combiner, DType, TypeExt};
use dialect_mkt::{
    BoundExpr, ChannelAcquireOp, ChannelPopOp, ChannelPushOp, ChannelReleaseOp, ForOp, MmaAsyncOp,
    MmaOp, ReadPageOp, RoleEndOp, RoleOp, TileBroadcastOp, TileCastOp, TileConstOp, TileReduceOp,
    TileType, TileZeroOp, WaitOp, WritePageOp, YieldOp, is_tile_math,
};
use pliron::{
    context::{Context, Ptr},
    op::Op,
    operation::Operation,
    value::Value,
};

use super::{bindings::Bindings, gemm::Loader, set_once};
use crate::{
    CodegenErr,
    elementwise::{ElementwiseFn, ElementwiseOp, ElementwiseScope},
    plan::TileTransfer,
};

/// The consumer of a whole Task: its math and the channels it uses, by index in the Task.
pub struct Consumer {
    pub stream: StreamLoop,
    /// Channels popped once, after the stream loop.
    pub side: Vec<usize>,
    pub out: usize,
    /// Inputs: the products, then the row sums, then the side tiles.
    pub epilogue: ElementwiseFn,
}

/// The consumer's stream loop. Every carried tile is `acc += pop(A) @ pop(B_i)` or
/// `acc += sum over a row of f(pop(A))`. Instead of `pop(A)`, all products may multiply
/// `g(pop(A), pop(F_0), ...)`, where a tile `F_j` has a value per column of `A`.
pub struct StreamLoop {
    pub num_steps: BoundExpr,
    /// Channel of the left operand, which all products share.
    pub a: usize,
    /// `g`, and the channels of the tiles `F_j`.
    pub lhs_map: Option<(ElementwiseFn, Vec<usize>)>,
    /// Channels of the right operands, one per product.
    pub b: Vec<usize>,
    pub row_sums: Vec<ElementwiseFn>,
    pub accum_dtype: DType,
    /// What each loop result accumulates.
    pub carried: Vec<Carried>,
}

impl StreamLoop {
    /// The position of an accumulator among the inputs of the epilogue: the products, then the row
    /// sums.
    pub fn input(&self, carried: Carried) -> usize {
        match carried {
            Carried::Product(i) => i,
            Carried::RowSum(i) => self.b.len() + i,
        }
    }

    /// The number of accumulators. The side tiles follow them among the inputs of the epilogue.
    pub fn num_accums(&self) -> usize {
        self.carried.len()
    }
}

/// What a loop-carried tile accumulates.
#[derive(Clone, Copy)]
pub enum Carried {
    Product(usize),
    RowSum(usize),
}

/// The stream loop of a consumer, and the ops around it.
pub struct ConsumerBody {
    pub stream: StreamLoop,
    /// The loop itself. Its results are the accumulators.
    pub for_op: ForOp,
    /// Every other op, except for the zeros that the accumulators start from.
    pub around_loop: Vec<Ptr<Operation>>,
}

/// Reads the stream loop of a consumer. Before it, there may only be tile math.
pub fn read_consumer_loop(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    bindings: &Bindings,
) -> Result<ConsumerBody, CodegenErr> {
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("@consumer of `@{task_name}`: {detail}"));
    let mut zeros: Vec<Value> = Vec::new();
    let mut around_loop = Vec::new();
    let mut ops = role.get_entry_block(ctx).iter(ctx);
    let for_op = loop {
        let op = ops.next().ok_or_else(|| unsupported("missing mkt.for"))?;
        if let Some(zero) = Operation::get_op::<TileZeroOp>(op, ctx) {
            zeros.push(zero.get_result_res(ctx));
        } else if let Some(for_op) = Operation::get_op::<ForOp>(op, ctx) {
            break for_op;
        } else if is_tile_math(ctx, op) {
            around_loop.push(op);
        } else {
            let opid = Operation::get_opid(op, ctx);
            return Err(unsupported(&format!(
                "unexpected op `{opid}` before mkt.for"
            )));
        }
    };
    let stream = read_stream_loop(ctx, task_name, for_op, bindings)?;
    let loop_ref = for_op.get_operation().deref(ctx);
    if loop_ref.operands().any(|init| !zeros.contains(&init)) {
        return Err(unsupported("accumulators must start from mkt.tile_zero"));
    }
    around_loop.extend(ops);
    Ok(ConsumerBody {
        stream,
        for_op,
        around_loop,
    })
}

/// Reads the consumer of a whole Task, whose channels `loader` fills.
pub fn read_consumer(
    ctx: &Context,
    task_name: &str,
    role: RoleOp,
    task_bindings: &Bindings,
    loader: &Loader,
) -> Result<Consumer, CodegenErr> {
    let bindings = task_bindings.enter_role(ctx, role);
    let unsupported =
        |detail: &str| CodegenErr::unsupported(format!("@consumer of `@{task_name}`: {detail}"));
    let ConsumerBody {
        stream,
        for_op,
        around_loop,
    } = read_consumer_loop(ctx, task_name, role, &bindings)?;

    let mut pages = PageOrigins::default();
    let mut side: Vec<usize> = Vec::new();
    let mut scope = TileScope::default();
    define_accums(ctx, &mut scope, &stream, for_op);
    let mut epilogue: Option<ElementwiseFn> = None;
    let mut out: Option<usize> = None;
    for op in around_loop {
        if Operation::is_op::<TileZeroOp>(op, ctx) {
            continue;
        }
        if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            let channel = pages
                .channel(read.get_operand_page(ctx))
                .ok_or_else(|| unsupported("mkt.read_page of an unknown page"))?;
            let position = side.iter().position(|&c| c == channel).unwrap_or_else(|| {
                side.push(channel);
                side.len() - 1
            });
            let input = stream.num_accums() + position;
            let load = loader
                .transfer(channel)
                .ok_or_else(|| unsupported("reads a page that @loader never fills"))?;
            let tile = read.get_result_tile(ctx);
            define_input_tile(ctx, &mut scope, tile, input, axis_of_1d(load))
                .ok_or_else(|| unsupported("mkt.read_page result is not mkt.tile"))?;
            pages.visit(ctx, op, &bindings);
        } else if let Some(write) = Operation::get_op::<WritePageOp>(op, ctx) {
            let f = scope
                .function(write.get_operand_tile(ctx))
                .ok_or_else(|| unsupported("mkt.write_page stores an unknown tile"))?;
            set_once(&mut epilogue, f, "mkt.write_page", task_name)?;
        } else if let Some(push) = Operation::get_op::<ChannelPushOp>(op, ctx) {
            if let Some(channel) = bindings.written_channel(push.get_operand_tx(ctx)) {
                set_once(&mut out, channel, "output mkt.ch_push", task_name)?;
            }
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                let opid = Operation::get_opid(op, ctx);
                unsupported(&format!("`{opid}` is not elementwise in the output tile"))
            })?;
        } else if !(pages.visit(ctx, op, &bindings)
            || Operation::is_op::<ChannelAcquireOp>(op, ctx)
            || Operation::is_op::<RoleEndOp>(op, ctx))
        {
            let opid = Operation::get_opid(op, ctx);
            return Err(unsupported(&format!("unsupported op `{opid}`")));
        }
    }

    Ok(Consumer {
        stream,
        side,
        out: out.ok_or_else(|| unsupported("missing output mkt.ch_push"))?,
        epilogue: epilogue.ok_or_else(|| unsupported("missing mkt.write_page"))?,
    })
}

fn read_stream_loop(
    ctx: &Context,
    task_name: &str,
    for_op: ForOp,
    bindings: &Bindings,
) -> Result<StreamLoop, CodegenErr> {
    let unsupported = |detail: &str| {
        CodegenErr::unsupported(format!("@consumer loop of `@{task_name}`: {detail}"))
    };
    let body = for_op.get_body_block(ctx);
    // Argument 0 is the step.
    let accums: Vec<Value> = body.deref(ctx).arguments().skip(1).collect();
    let position = |v: Value| accums.iter().position(|&a| a == v);

    let mut pages = PageOrigins::default();
    let mut popped: Vec<usize> = Vec::new();
    let mut scope = TileScope::default();
    // The left operands of the products: pages of a channel, or functions of its tiles.
    let mut lhs: Option<usize> = None;
    let mut lhs_functions: Vec<ElementwiseFn> = Vec::new();
    let mut rhs: Vec<usize> = Vec::new();
    // Tiles are the right operands of these products, the left operand, or factors of it.
    let products_of_tiles = body
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<MmaOp>(op, ctx));
    let rhs_tiles: Vec<Value> = products_of_tiles
        .map(|mma| mma.get_operand_rhs(ctx))
        .collect();
    let mut rhs_channels: HashMap<Value, usize> = HashMap::new();
    let mut read_channels: Vec<usize> = Vec::new();
    let mut factors: Vec<usize> = Vec::new();
    let mut row_sums: Vec<ElementwiseFn> = Vec::new();
    // For a value that holds an accumulator plus this step's share: the position of that
    // accumulator, and what it accumulates. A product is in flight until its `mkt.wait`.
    let mut in_flight: HashMap<Value, (usize, Carried)> = HashMap::new();
    let mut done: HashMap<Value, (usize, Carried)> = HashMap::new();
    let mut yielded: Vec<Value> = Vec::new();

    for op in body.iter(ctx) {
        if let Some(mma) = Operation::get_op::<MmaAsyncOp>(op, ctx) {
            let channel = |page| {
                pages
                    .channel(page)
                    .ok_or_else(|| unsupported("MMA operands must be popped in the same iteration"))
            };
            let a = channel(mma.get_operand_lhs(ctx))?;
            let b = channel(mma.get_operand_rhs(ctx))?;
            if *lhs.get_or_insert(a) != a {
                return Err(unsupported("all products must share their left operand"));
            }
            let at = position(mma.get_operand_accum(ctx))
                .ok_or_else(|| unsupported("a product must add to a carried accumulator"))?;
            in_flight.insert(
                mma.get_result_out_accum(ctx),
                (at, Carried::Product(rhs.len())),
            );
            rhs.push(b);
            // The first two operands, both pages, come back as the first two results.
            let op_ref = op.deref(ctx);
            for (page, returned) in op_ref.operands().zip(op_ref.results()).take(2) {
                pages.pass_on(page, returned);
            }
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            let channel = pages
                .channel(read.get_operand_page(ctx))
                .ok_or_else(|| unsupported("mkt.read_page of an unknown page"))?;
            let tile = read.get_result_tile(ctx);
            if rhs_tiles.contains(&tile) {
                rhs_channels.insert(tile, channel);
            } else {
                // The left operand is 2D, and a 1D tile has a value for each of its columns.
                let is_1d = TileType::of_value(ctx, tile).is_ok_and(|ty| ty.shape().len() == 1);
                let input = if is_1d {
                    factors.push(channel);
                    factors.len()
                } else {
                    read_channels.push(channel);
                    0
                };
                define_input_tile(ctx, &mut scope, tile, input, 1)
                    .ok_or_else(|| unsupported("mkt.read_page result is not mkt.tile"))?;
            }
            pages.visit(ctx, op, bindings);
        } else if let Some(mma) = Operation::get_op::<MmaOp>(op, ctx) {
            let at = position(mma.get_operand_accum(ctx))
                .ok_or_else(|| unsupported("a product must add to a carried accumulator"))?;
            let function = scope.function(mma.get_operand_lhs(ctx)).ok_or_else(|| {
                unsupported("a left operand must be elementwise in the tiles of this step")
            })?;
            let channel = rhs_channels.get(&mma.get_operand_rhs(ctx)).ok_or_else(|| {
                unsupported("a right operand must be popped in the same iteration")
            })?;
            done.insert(mma.get_result_res(ctx), (at, Carried::Product(rhs.len())));
            lhs_functions.push(function);
            rhs.push(*channel);
        } else if let Some(sum) = Operation::get_op::<TileReduceOp>(op, ctx) {
            let Combiner::Add = sum.combiner(ctx);
            let at = position(sum.get_operand_accum(ctx))
                .ok_or_else(|| unsupported("a row sum must add to a carried accumulator"))?;
            let f = scope
                .function(sum.get_operand_input(ctx))
                .ok_or_else(|| unsupported("a row sum must be elementwise in the left operand"))?;
            if sum.dims(ctx) != [1] || f.result_dtype() != DType::F32 {
                return Err(unsupported("only f32 sums along a row are supported"));
            }
            if f.num_inputs() > 1 {
                return Err(unsupported("a row sum must read the left operand alone"));
            }
            done.insert(
                sum.get_result_res(ctx),
                (at, Carried::RowSum(row_sums.len())),
            );
            row_sums.push(f);
        } else if is_tile_math(ctx, op) {
            define_tile_math(ctx, &mut scope, op).ok_or_else(|| {
                let opid = Operation::get_opid(op, ctx);
                unsupported(&format!("`{opid}` is not elementwise in the left operand"))
            })?;
        } else if Operation::is_op::<YieldOp>(op, ctx) {
            yielded = op.deref(ctx).operands().collect();
        } else if pages.visit(ctx, op, bindings) {
            if Operation::is_op::<WaitOp>(op, ctx) {
                for (awaited, ready) in waited_values(ctx, op) {
                    if let Some(&accum) = in_flight.get(&awaited) {
                        done.insert(ready, accum);
                    }
                }
            } else if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx)
                && let Some(channel) = pages.channel(pop.get_result_page(ctx))
            {
                if popped.contains(&channel) {
                    return Err(unsupported("a channel is popped twice per step"));
                }
                popped.push(channel);
            }
        } else {
            let opid = Operation::get_opid(op, ctx);
            return Err(unsupported(&format!("unsupported op `{opid}`")));
        }
    }

    let lhs_map = match (lhs, lhs_functions.pop()) {
        (_, None) => None,
        (None, Some(function)) if lhs_functions.iter().all(|other| *other == function) => {
            Some((function, factors))
        }
        _ => return Err(unsupported("all products must share their left operand")),
    };
    let lhs = lhs
        .or_else(|| lhs_map.as_ref().and(read_channels.first().copied()))
        .ok_or_else(|| unsupported("missing a product"))?;
    if read_channels.iter().any(|&channel| channel != lhs) {
        return Err(unsupported(
            "reads a 2D tile that is neither operand of a product",
        ));
    }
    // A step that is computed but not carried on would silently disappear.
    let mut carried = Vec::with_capacity(accums.len());
    for (i, value) in yielded.iter().enumerate() {
        match done.get(value) {
            Some(&(at, what)) if at == i => carried.push(what),
            _ => return Err(unsupported("must add each step to its carried accumulator")),
        }
    }
    if carried.len() != rhs.len() + row_sums.len() {
        return Err(unsupported("a product or row sum is not carried"));
    }

    let mut accum_dtype = None;
    for &accum in &accums {
        let dtype = TileType::of_value(ctx, accum)
            .map_err(|_| unsupported("accumulator is not mkt.tile"))?
            .dtype();
        if *accum_dtype.get_or_insert(dtype) != dtype {
            return Err(unsupported("accumulators have different dtypes"));
        }
    }
    Ok(StreamLoop {
        num_steps: for_op
            .get_attr_bound(ctx)
            .ok_or_else(|| unsupported("missing bound"))?
            .bound()
            .clone(),
        a: lhs,
        lhs_map,
        b: rhs,
        row_sums,
        accum_dtype: accum_dtype.ok_or_else(|| unsupported("carries no accumulator"))?,
        carried,
    })
}

// =======================================================================
// Pages
// =======================================================================

/// The channel each page came from. Ops take a page and hand it on as a new SSA value, because
/// pages are linear, so a page is followed through every op that returns it.
#[derive(Default)]
struct PageOrigins(HashMap<Value, usize>);

impl PageOrigins {
    /// Notes `op`'s effect if it pops, reads, waits for or releases pages. Returns whether
    /// it was such an op.
    fn visit(&mut self, ctx: &Context, op: Ptr<Operation>, bindings: &Bindings) -> bool {
        if let Some(pop) = Operation::get_op::<ChannelPopOp>(op, ctx) {
            if let Some(channel) = bindings.read_channel(pop.get_operand_rx(ctx)) {
                self.0.insert(pop.get_result_page(ctx), channel);
            }
        } else if let Some(read) = Operation::get_op::<ReadPageOp>(op, ctx) {
            self.pass_on(read.get_operand_page(ctx), read.get_result_out_page(ctx));
        } else if Operation::is_op::<WaitOp>(op, ctx) {
            for (awaited, ready) in waited_values(ctx, op) {
                self.pass_on(awaited, ready);
            }
        } else {
            return Operation::is_op::<ChannelReleaseOp>(op, ctx);
        }
        true
    }

    fn pass_on(&mut self, from: Value, to: Value) {
        if let Some(&channel) = self.0.get(&from) {
            self.0.insert(to, channel);
        }
    }

    fn channel(&self, page: Value) -> Option<usize> {
        self.0.get(&page).copied()
    }
}

/// Pairs each value that a `mkt.wait` awaits with the result that replaces it. Operand 0 is the
/// token.
fn waited_values(ctx: &Context, wait: Ptr<Operation>) -> Vec<(Value, Value)> {
    let op = wait.deref(ctx);
    op.operands().skip(1).zip(op.results()).collect()
}

// =======================================================================
// Elementwise Tile Math
// =======================================================================

/// The elementwise math on the tiles of a Task.
///
/// A 1D tile holds a value for each row of the output tile, such as a row sum, or one for each
/// column, such as a bias. Its size does not tell which, because an output tile can be square.
#[derive(Default)]
pub struct TileScope {
    math: ElementwiseScope,
    /// The axis of the output tile that each 1D tile runs along: 0 for a value per row, 1 for a
    /// value per column. The tile of a constant has none.
    axes: HashMap<Value, usize>,
}

impl TileScope {
    /// The function computing `tile`, or `None` if it is unknown.
    pub fn function(&self, tile: Value) -> Option<ElementwiseFn> {
        self.math.function(tile)
    }
}

/// Defines the results of a loop with the accumulators of `stream` as the first inputs.
pub fn define_accums(ctx: &Context, scope: &mut TileScope, stream: &StreamLoop, for_op: ForOp) {
    let results = for_op.get_operation().deref(ctx);
    for (result, &carried) in results.results().zip(&stream.carried) {
        let input = ElementwiseOp::Input(stream.input(carried));
        scope.math.define(result, input, stream.accum_dtype);
        if let Carried::RowSum(_) = carried {
            scope.axes.insert(result, 0);
        }
    }
}

/// The axis of the output tile that a 1D tile runs along if `load` fills it.
pub fn axis_of_1d(load: &TileTransfer) -> usize {
    if load.runs_along_rows() { 0 } else { 1 }
}

/// Defines `tile` as input `input`. If it is 1D, it runs along `axis` of the output tile. Returns
/// `None` if it is not a tile.
pub fn define_input_tile(
    ctx: &Context,
    scope: &mut TileScope,
    tile: Value,
    input: usize,
    axis: usize,
) -> Option<()> {
    let ty = TileType::of_value(ctx, tile).ok()?;
    scope
        .math
        .define(tile, ElementwiseOp::Input(input), ty.dtype());
    if ty.shape().len() == 1 {
        scope.axes.insert(tile, axis);
    }
    Some(())
}

/// Adds an elementwise tile op to `scope`. Returns `None` if the op or one of its operands
/// has no elementwise meaning there.
pub fn define_tile_math(ctx: &Context, scope: &mut TileScope, op: Ptr<Operation>) -> Option<()> {
    let res = op.deref(ctx).get_result(0);
    if let Some(b) = Operation::get_op::<TileBroadcastOp>(op, ctx) {
        // Every element of the row or the column reads the same value, so it has to go back along
        // the axis that it came from. A constant has no axis and may go anywhere.
        let input = b.get_operand_input(ctx);
        let dims = b.dims(ctx);
        let keeps_axes = match scope.axes.get(&input) {
            Some(&axis) => dims == [axis],
            None => true,
        };
        return keeps_axes.then(|| scope.math.alias(res, input))?;
    }
    let math = if let Some(c) = Operation::get_op::<TileConstOp>(op, ctx) {
        ElementwiseOp::Const(c.value(ctx))
    } else if Operation::is_op::<TileCastOp>(op, ctx) {
        ElementwiseOp::Cast(scope.math.get(op.deref(ctx).get_operand(0))?)
    } else {
        scope.math.apply(ctx, op)?
    };
    let dtype = TileType::of_value(ctx, res).ok()?.dtype();
    scope.math.define(res, math, dtype);
    let op_ref = op.deref(ctx);
    let mut axes = op_ref
        .operands()
        .filter_map(|x| scope.axes.get(&x).copied());
    if let Some(axis) = axes.next() {
        // A value per row and one per column have no element in common.
        if axes.any(|other| other != axis) {
            return None;
        }
        scope.axes.insert(res, axis);
    }
    Some(())
}
