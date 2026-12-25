//! Tile math beyond the MMA: elementwise ops, constants, broadcasts and reductions.
//!
//! These ops are pure functions of tile values and mean the same thing in both
//! stages, so `WarpSpecialize` moves them into the consumer role unchanged.
//! They all implement [`TileMathOpInterface`].

use common::{Combiner, DType, TypeExt, impl_same_type_unary_op};
use pliron::{
    builtin::{
        attributes::FPDoubleAttr,
        op_interfaces::{
            NOpdsInterface, OneOpdInterface, OneResultInterface, SameOperandsAndResultType,
            SameOperandsType, SameResultsType,
        },
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::{op_interface, op_interface_impl, pliron_op},
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    attributes::{CombinerAttr, DimsAttr},
    ops::tile::{TileCastOp, TileReluOp},
    types::TileType,
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TileMathErr {
    #[error("tile math ops have exactly one result")]
    NotOneResult,
    #[error("mkt.tile_const is missing its value")]
    MissingValue,
    #[error("mkt.tile_reduce is missing its combiner")]
    MissingCombiner,
    #[error("mkt.tile_const must have a floating-point dtype")]
    NonFloatConst,
    #[error("{op_name} dims {dims:?} do not map tile {from:?} to {to:?}")]
    BadDims {
        op_name: &'static str,
        dims: Vec<usize>,
        from: Vec<i64>,
        to: Vec<i64>,
    },
    #[error("{op_name} must not change the dtype")]
    DTypeChanged { op_name: &'static str },
}

// =======================================================================
// TileMathOpInterface
// =======================================================================

/// A pure op from tiles to one tile.
///
/// The verifier checks that every operand and the only result are
/// [`TileType`]s. Passes use this interface to move or replay tile math
/// without knowing the individual ops.
#[op_interface]
pub trait TileMathOpInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let op_ref = op.get_operation().deref(ctx);
        if op_ref.get_num_results() != 1 {
            return verify_err!(loc, TileMathErr::NotOneResult);
        }
        for v in op_ref.operands().chain(op_ref.results()) {
            TileType::of_value(ctx, v).map_err(|e| verify_error!(loc.clone(), e))?;
        }
        Ok(())
    }
}

/// Whether `op` implements [`TileMathOpInterface`].
pub fn is_tile_math(ctx: &Context, op: Ptr<Operation>) -> bool {
    op_cast::<dyn TileMathOpInterface>(&*Operation::get_op_dyn(op, ctx)).is_some()
}

#[op_interface_impl]
impl TileMathOpInterface for TileCastOp {}
#[op_interface_impl]
impl TileMathOpInterface for TileReluOp {}

// =======================================================================
// Elementwise Ops (`tile_silu`, `tile_rsqrt`, `tile_add`, `tile_mul`)
// =======================================================================

macro_rules! same_type_binary {
    ($op:ident) => {
        impl $op {
            /// Creates the op. The result has the operands' type; the op's interfaces
            /// check that both operands share it.
            pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Result<Self> {
                let ty = lhs.get_type(ctx);
                let info = Self::get_concrete_op_info();
                let op = Operation::new(ctx, info, vec![ty], vec![lhs, rhs], vec![], 0);
                op.deref(ctx).verify(ctx)?;
                Ok(Self { op })
            }
        }
    };
}

/// `silu(x) = x / (1 + exp(-x))` on every element.
#[pliron_op(
    name = "mkt.tile_silu",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [
        OneOpdInterface, OneResultInterface, SameOperandsType, SameResultsType,
        SameOperandsAndResultType, TileMathOpInterface,
    ],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct TileSiluOp;

impl_same_type_unary_op!(TileSiluOp, TileType);

/// `rsqrt(x) = 1 / sqrt(x)` on every element.
#[pliron_op(
    name = "mkt.tile_rsqrt",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [
        OneOpdInterface, OneResultInterface, SameOperandsType, SameResultsType,
        SameOperandsAndResultType, TileMathOpInterface,
    ],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct TileRsqrtOp;

impl_same_type_unary_op!(TileRsqrtOp, TileType);

/// Elementwise sum of two tiles of one type.
#[pliron_op(
    name = "mkt.tile_add",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: TileType, rhs: TileType),
    results = (res: TileType),
    interfaces = [
        NOpdsInterface<2>, OneResultInterface, SameOperandsType, SameResultsType,
        SameOperandsAndResultType, TileMathOpInterface,
    ],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct TileAddOp;

same_type_binary!(TileAddOp);

/// Elementwise product of two tiles of one type.
#[pliron_op(
    name = "mkt.tile_mul",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (lhs: TileType, rhs: TileType),
    results = (res: TileType),
    interfaces = [
        NOpdsInterface<2>, OneResultInterface, SameOperandsType, SameResultsType,
        SameOperandsAndResultType, TileMathOpInterface,
    ],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct TileMulOp;

same_type_binary!(TileMulOp);

// =======================================================================
// TileConstOp (`mkt.tile_const`)
// =======================================================================

/// A tile filled with one compile-time constant.
///
/// ```text
/// eps = mkt.tile_const <1e-6> : mkt.tile <[128], f32>
/// ```
#[pliron_op(
    name = "mkt.tile_const",
    format = "`<` attr($tile_const_value, $FPDoubleAttr) `> : ` type($0)",
    attributes = (tile_const_value: FPDoubleAttr),
    results = (res: TileType),
    interfaces = [NOpdsInterface<0>, OneResultInterface, TileMathOpInterface],
)]
#[derive(Debug)]
pub struct TileConstOp;

impl TileConstOp {
    pub fn new(ctx: &mut Context, value: f64, shape: Vec<i64>, dtype: DType) -> Result<Self> {
        let ty = TileType::get(ctx, shape, dtype).into();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![], vec![], 0);
        let this = Self { op };
        this.set_attr_tile_const_value(ctx, FPDoubleAttr::from(value));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The constant's value.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn value(&self, ctx: &Context) -> f64 {
        self.get_attr_tile_const_value(ctx)
            .expect("mkt.tile_const has a value")
            .clone()
            .into()
    }
}

impl Verify for TileConstOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_tile_const_value(ctx).is_none() {
            return verify_err!(self.loc(ctx), TileMathErr::MissingValue);
        }
        if !shape_and_dtype(ctx, self.get_result_res(ctx))?.1.is_float() {
            return verify_err!(self.loc(ctx), TileMathErr::NonFloatConst);
        }
        Ok(())
    }
}

// =======================================================================
// TileBroadcastOp (`mkt.tile_broadcast`)
// =======================================================================

/// Repeats a tile along the result dimensions not listed in `dims`; operand
/// dimension `i` becomes result dimension `dims[i]`.
///
/// ```text
/// // one scale per row:  res[m, n] = s[m]
/// sb = mkt.tile_broadcast (s) <dims = [0]>
///        : (mkt.tile <[128], f32>) -> (mkt.tile <[128, 128], f32>)
/// ```
///
/// It says how a tile is indexed, not that a copy exists: a target reads the
/// operand directly.
#[pliron_op(
    name = "mkt.tile_broadcast",
    format = "`(` $0 `) <dims = ` attr($tile_broadcast_dims, $DimsAttr) `> : ` typesig",
    attributes = (tile_broadcast_dims: DimsAttr),
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [OneOpdInterface, OneResultInterface, TileMathOpInterface],
)]
#[derive(Debug)]
pub struct TileBroadcastOp;

impl TileBroadcastOp {
    pub fn new(ctx: &mut Context, input: Value, shape: Vec<i64>, dims: Vec<usize>) -> Result<Self> {
        let dtype = shape_and_dtype(ctx, input)?.1;
        let ty = TileType::get(ctx, shape, dtype).into();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_tile_broadcast_dims(ctx, DimsAttr::new(dims));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The result dimension each operand dimension maps to (empty if missing,
    /// which the verifier rejects for any tile that has dimensions).
    pub fn dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_tile_broadcast_dims(ctx)
            .map(|d| d.dims().to_vec())
            .unwrap_or_default()
    }
}

impl Verify for TileBroadcastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op_name = "mkt.tile_broadcast";
        let (from, from_dtype) = shape_and_dtype(ctx, self.get_operand_input(ctx))?;
        let (to, to_dtype) = shape_and_dtype(ctx, self.get_result_res(ctx))?;
        if from_dtype != to_dtype {
            return verify_err!(self.loc(ctx), TileMathErr::DTypeChanged { op_name });
        }
        let dims = self.dims(ctx);
        let maps = dims.len() == from.len()
            && are_distinct(&dims)
            && dims.iter().zip(&from).all(|(&d, n)| to.get(d) == Some(n));
        if !maps {
            return verify_err!(
                self.loc(ctx),
                TileMathErr::BadDims {
                    op_name,
                    dims,
                    from,
                    to
                }
            );
        }
        Ok(())
    }
}

// =======================================================================
// TileReduceOp (`mkt.tile_reduce`)
// =======================================================================

/// Combines `input` over `dims`, then combines that with `accum`: one step of a
/// streamed reduction. With `add`, `res = accum + sum of input over dims`.
///
/// ```text
/// next = mkt.tile_reduce (sq, acc) <op = add, dims = [1]>
///          : (mkt.tile <[128, 64], f32>, mkt.tile <[128], f32>) -> (mkt.tile <[128], f32>)
/// ```
#[pliron_op(
    name = "mkt.tile_reduce",
    format = "`(` $0 `, ` $1 `) <op = ` attr($tile_reduce_combiner, $CombinerAttr) `, dims = ` attr($tile_reduce_dims, $DimsAttr) `> : ` typesig",
    attributes = (tile_reduce_combiner: CombinerAttr, tile_reduce_dims: DimsAttr),
    operands = (input: TileType, accum: TileType),
    results = (res: TileType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, TileMathOpInterface],
)]
#[derive(Debug)]
pub struct TileReduceOp;

impl TileReduceOp {
    pub fn new(
        ctx: &mut Context,
        combiner: Combiner,
        input: Value,
        accum: Value,
        dims: Vec<usize>,
    ) -> Result<Self> {
        let ty = accum.get_type(ctx);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![input, accum], vec![], 0);
        let this = Self { op };
        this.set_attr_tile_reduce_combiner(ctx, CombinerAttr::new(combiner));
        this.set_attr_tile_reduce_dims(ctx, DimsAttr::new(dims));
        this.verify(ctx)?;
        Ok(this)
    }

    /// How elements are combined.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn combiner(&self, ctx: &Context) -> Combiner {
        self.get_attr_tile_reduce_combiner(ctx)
            .expect("mkt.tile_reduce has a combiner")
            .combiner()
    }

    /// The input dimensions that are reduced away (empty if missing, which the
    /// verifier rejects).
    pub fn dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_tile_reduce_dims(ctx)
            .map(|d| d.dims().to_vec())
            .unwrap_or_default()
    }
}

impl Verify for TileReduceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op_name = "mkt.tile_reduce";
        if self.get_attr_tile_reduce_combiner(ctx).is_none() {
            return verify_err!(self.loc(ctx), TileMathErr::MissingCombiner);
        }
        let (from, from_dtype) = shape_and_dtype(ctx, self.get_operand_input(ctx))?;
        let acc = shape_and_dtype(ctx, self.get_operand_accum(ctx))?;
        let (to, to_dtype) = shape_and_dtype(ctx, self.get_result_res(ctx))?;
        if from_dtype != to_dtype || acc.1 != to_dtype {
            return verify_err!(self.loc(ctx), TileMathErr::DTypeChanged { op_name });
        }
        let dims = self.dims(ctx);
        let kept: Vec<i64> = (0..from.len())
            .filter(|d| !dims.contains(d))
            .map(|d| from[d])
            .collect();
        let valid = !dims.is_empty()
            && are_distinct(&dims)
            && dims.iter().all(|&d| d < from.len())
            && kept == to
            && acc.0 == to;
        if !valid {
            return verify_err!(
                self.loc(ctx),
                TileMathErr::BadDims {
                    op_name,
                    dims,
                    from,
                    to
                }
            );
        }
        Ok(())
    }
}

// =======================================================================
// Helpers
// =======================================================================

fn shape_and_dtype(ctx: &Context, v: Value) -> Result<(Vec<i64>, DType)> {
    let t = TileType::of_value(ctx, v)?;
    Ok((t.shape().to_vec(), t.dtype()))
}

fn are_distinct(dims: &[usize]) -> bool {
    dims.iter().enumerate().all(|(i, d)| !dims[..i].contains(d))
}
