//! From the fields of an `mkf.kernel` body to tiles, and from `mkf` ops to tile math.
//!
//! A field says which axes it has but not their order. A tile is an array, so it needs an order.
//! [`FieldTiles`] decides it for every field before any op is lowered: the inputs take it from their
//! access maps, and the results of ops from their operands.
//!
//! If a Task reads a position at run time, as in `W[ids[d0, d1], d2, d3]`, it does so for a single
//! element of `ids`. All axes of `ids` then have one position per Task, so tiles have one
//! dimension of size 1 for them together. A Task that multiplies `x[d0, k]` by
//! `W[ids[d0, d1], k, n]` therefore has the same tiles as one that multiplies matrices.

use std::collections::HashMap;

use common::{TypeExt, elementwise_kind};
use dialect_mkf::{
    access::AccessMap,
    axis::{AxisId, AxisSet},
    interfaces::ReduceOpInterface,
    ops::{
        constant::ConstOp, contract::ContractOp, elementwise::CastOp, kernel::KernelOp,
        reduce::ReduceOp,
    },
    types::FieldType,
};
use dialect_mks::{ScheduleAttr, position_axes};
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    input_err_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::TypedHandle,
    value::Value,
};

use super::{LowerMksErr, task::tile_size, unsupported};
use crate::{
    ops::{MmaOp, TileBroadcastOp, TileCastOp, TileConstOp, TileReduceOp, build_elementwise},
    types::TileType,
};

/// The tile that holds each `mkf.field` of one kernel body.
pub(super) struct FieldTiles {
    schedule: ScheduleAttr,
    /// The axes that select the positions which are read at run time. The first one stands for all
    /// of them in tiles.
    position_axes: AxisSet,
    /// The axis of each tile dimension, for every field of the body.
    axes: HashMap<Value, Vec<AxisId>>,
    /// The tiles of the fields that have been lowered so far.
    tiles: HashMap<Value, Value>,
    /// The constants. They become tiles where they are used, in the shape that is needed there.
    consts: HashMap<Value, f64>,
}

impl FieldTiles {
    /// Decides the dimension order of every field in the body of `kernel`.
    ///
    /// # Errors
    ///
    /// Returns an error if a contraction does not have the layout that `mkt.mma` needs.
    pub(super) fn new(
        ctx: &Context,
        kernel: KernelOp,
        in_accesses: &[AccessMap],
        schedule: &ScheduleAttr,
    ) -> Result<Self> {
        let position_axes = position_axes(ctx, kernel);
        let body = kernel.get_body_block(ctx);
        let in_axes = in_accesses.iter().map(AccessMap::axis_ids);
        let mut axes: HashMap<Value, Vec<AxisId>> = body
            .deref(ctx)
            .arguments()
            .zip(in_axes.map(|axes| tile_axes(&axes, position_axes)))
            .collect();
        let mut consts = HashMap::new();
        for op in body.iter(ctx) {
            let op_ref = op.deref(ctx);
            if op_ref.get_num_results() != 1 {
                continue;
            }
            let res = op_ref.get_result(0);
            let operands: Vec<&[AxisId]> = op_ref.operands().map(|v| &axes[&v][..]).collect();
            let order = if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
                // `mkt.mma` multiplies [M, K] by [K, N]. If the tile sizes are equal, a transposed
                // operand has the right tile shape and the wrong contents, so check the axes.
                let reduced = c.reduced_axes(ctx).unwrap_or_default();
                match (operands[0], operands[1]) {
                    (&[m, k], &[k2, n])
                        if k == k2 && m != n && reduced == AxisSet::singleton(k) =>
                    {
                        vec![m, n]
                    }
                    _ => {
                        return unsupported(
                            "contraction operands must be laid out as [M, K] x [K, N] -> [M, N]",
                        );
                    }
                }
            } else {
                if let Some(c) = Operation::get_op::<ConstOp>(op, ctx) {
                    consts.insert(res, c.value(ctx));
                }
                let wanted: Vec<AxisId> = FieldType::of_value(ctx, res)?.axes().iter().collect();
                let wanted = AxisSet::from_axes(&tile_axes(&wanted, position_axes));
                // Keep the order of an operand that has every axis of the result.
                match operands
                    .iter()
                    .find(|o| wanted.iter().all(|a| o.contains(&a)))
                {
                    Some(o) => o.iter().copied().filter(|&a| wanted.contains(a)).collect(),
                    None => wanted.iter().collect(),
                }
            };
            axes.insert(res, order);
        }
        Ok(Self {
            schedule: schedule.clone(),
            position_axes,
            axes,
            tiles: HashMap::new(),
            consts,
        })
    }

    /// Records that `tile` holds `field`.
    pub(super) fn insert(&mut self, field: Value, tile: Value) {
        self.tiles.insert(field, tile);
    }

    /// The shape of a tile with the dimensions `axes`.
    fn shape(&self, axes: &[AxisId]) -> Result<Vec<i64>> {
        axes.iter()
            .map(|&axis| tile_size(&self.schedule, axis))
            .collect()
    }

    /// The type of the tile that holds `field`.
    pub(super) fn tile_type(&self, ctx: &Context, field: Value) -> Result<TypedHandle<TileType>> {
        let dtype = FieldType::of_value(ctx, field)?.dtype();
        Ok(TileType::get(ctx, self.shape(&self.axes[&field])?, dtype))
    }

    /// Returns `field` as the tile of a tensor with the dimensions `axes`. Adds a constant or a
    /// broadcast to `block` if it takes one.
    ///
    /// # Errors
    ///
    /// Returns an error if `field` has an axis that is not in `axes`.
    pub(super) fn get(
        &self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        field: Value,
        axes: &[AxisId],
    ) -> Result<Value> {
        let axes = &tile_axes(axes, self.position_axes)[..];
        let shape = self.shape(axes)?;
        if let Some(&value) = self.consts.get(&field) {
            let dtype = FieldType::of_value(ctx, field)?.dtype();
            let op = TileConstOp::new(ctx, value, shape, dtype)?;
            op.get_operation().insert_at_back(block, ctx);
            return Ok(op.get_result_res(ctx));
        }
        let tile = self.tiles[&field];
        let from = &self.axes[&field];
        if from == axes {
            return Ok(tile);
        }
        let dims = from
            .iter()
            .map(|a| axes.iter().position(|b| a == b))
            .collect::<Option<Vec<_>>>();
        let Some(dims) = dims else {
            return unsupported("a tile has an axis that its user does not have");
        };
        let op = TileBroadcastOp::new(ctx, tile, shape, dims)?;
        op.get_operation().insert_at_back(block, ctx);
        Ok(op.get_result_res(ctx))
    }

    /// Adds the tile op for the elementwise op or constant `op` to `block`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no tile op for `op`.
    pub(super) fn lower_elementwise(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        op: Ptr<Operation>,
    ) -> Result<()> {
        if Operation::is_op::<ConstOp>(op, ctx) {
            return Ok(());
        }
        let res = op.deref(ctx).get_result(0);
        let axes = self.axes[&res].clone();
        let fields: Vec<Value> = op.deref(ctx).operands().collect();
        let args = fields
            .iter()
            .map(|&f| self.get(ctx, block, f, &axes))
            .collect::<Result<Vec<_>>>()?;

        let tile_op = if Operation::is_op::<CastOp>(op, ctx) {
            let dtype = FieldType::of_value(ctx, res)?.dtype();
            TileCastOp::new(ctx, args[0], dtype)?.get_operation()
        } else if let Some(kind) = elementwise_kind(ctx, op) {
            build_elementwise(ctx, kind, &args)?
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerMksErr::UnsupportedOp { op_name });
        };
        tile_op.insert_at_back(block, ctx);
        let tile = tile_op.deref(ctx).get_result(0);
        self.insert(res, tile);
        Ok(())
    }

    /// Adds one step of the contraction or reduction `op` to `block`. `acc` is the accumulator before
    /// the step. Returns the accumulator after it.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no tile op for `op`.
    pub(super) fn lower_reduction(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        op: Ptr<Operation>,
        acc: Value,
    ) -> Result<Value> {
        let tile_op = if let Some(c) = Operation::get_op::<ContractOp>(op, ctx) {
            let [l, r] = [c.get_operand_lhs(ctx), c.get_operand_rhs(ctx)].map(|v| self.tiles[&v]);
            MmaOp::new(ctx, l, r, acc)?.get_operation()
        } else if let Some(r) = Operation::get_op::<ReduceOp>(op, ctx) {
            let input = r.get_operand_input(ctx);
            let reduced = r.reduced_axes(ctx).unwrap_or_default();
            let axes = self.axes[&input].clone();
            let dims = (0..axes.len())
                .filter(|&d| reduced.contains(axes[d]))
                .collect();
            let tile = self.get(ctx, block, input, &axes)?;
            TileReduceOp::new(ctx, r.combiner(ctx), tile, acc, dims)?.get_operation()
        } else {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return input_err_noloc!(LowerMksErr::UnsupportedOp { op_name });
        };
        tile_op.insert_at_back(block, ctx);
        Ok(tile_op.deref(ctx).get_result(0))
    }
}

/// The dimensions of the tile for a tensor with the dimensions `axes`. Those in `position_axes`
/// become one, at the place of the last of them, and the first of all `position_axes` stands for it.
fn tile_axes(axes: &[AxisId], position_axes: AxisSet) -> Vec<AxisId> {
    let last = axes.iter().rposition(|&axis| position_axes.contains(axis));
    let kept = axes.iter().enumerate().filter_map(|(dim, &axis)| {
        if Some(dim) == last {
            position_axes.iter().next()
        } else {
            (!position_axes.contains(axis)).then_some(axis)
        }
    });
    kept.collect()
}
