//! Math on tiles, except for the MMA: constants, elementwise ops, broadcasts and reductions.
//!
//! These ops are pure functions of tile values and mean the same in Stage A and Stage B. All but
//! `mkt.tile_zero` implement [`TileMathOpInterface`], and warp specialization copies those into
//! the consumer role unchanged.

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
    derive::{op_interface, pliron_op},
    op::{Op, op_cast},
    operation::Operation,
    result::Result,
    r#type::{Typed, TypedHandle},
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    attributes::{CombinerAttr, DimsAttr},
    types::TileType,
};

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of tile math.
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
    #[error("mkt.tile_cast must not change the shape, got {from:?} to {to:?}")]
    ShapeChanged { from: Vec<i64>, to: Vec<i64> },
}

// =======================================================================
// TileMathOpInterface
// =======================================================================

/// A pure op from tiles to one tile.
///
/// The verifier checks that every operand and the only result are [`TileType`]s. Passes use this
/// interface to copy tile math without knowing the individual ops.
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

// =======================================================================
// Elementwise Ops That Keep the Type: ReLU, SiLU, rsqrt, Add and Mul
// =======================================================================

/// Implements `new(ctx, lhs, rhs)` for an op with two operands and one result of the same type.
macro_rules! impl_same_type_binary_op {
    ($op:ident) => {
        impl $op {
            /// Creates the op. The result has the type of the operands.
            ///
            /// # Errors
            ///
            /// Returns an error if the operands are not tiles of one type.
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

/// `relu(x) = max(x, 0)` on every element.
#[pliron_op(
    name = "mkt.tile_relu",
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
pub struct TileReluOp;

impl_same_type_unary_op!(TileReluOp, TileType);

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

impl_same_type_binary_op!(TileAddOp);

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

impl_same_type_binary_op!(TileMulOp);

// =======================================================================
// TileCastOp (`mkt.tile_cast`)
// =======================================================================

/// Converts every element to the dtype of the result.
#[pliron_op(
    name = "mkt.tile_cast",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [OneOpdInterface, OneResultInterface, TileMathOpInterface],
)]
#[derive(Debug)]
pub struct TileCastOp;

impl TileCastOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tile.
    pub fn new(ctx: &mut Context, input: Value, dtype: DType) -> Result<Self> {
        let shape = shape_and_dtype(ctx, input)?.0;
        let ty = TileType::get(ctx, shape, dtype).into();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![input], vec![], 0);
        Ok(Self { op })
    }
}

impl Verify for TileCastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let from = shape_and_dtype(ctx, self.get_operand_input(ctx))?.0;
        let to = shape_and_dtype(ctx, self.get_result_res(ctx))?.0;
        if from != to {
            return verify_err!(self.loc(ctx), TileMathErr::ShapeChanged { from, to });
        }
        Ok(())
    }
}

// =======================================================================
// TileZeroOp (`mkt.tile_zero`) and TileConstOp (`mkt.tile_const`)
// =======================================================================

/// A tile of zeros: the first accumulator of a stream loop.
#[pliron_op(
    name = "mkt.tile_zero",
    format = "`: ` type($0)",
    results = (res: TileType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct TileZeroOp;

impl TileZeroOp {
    /// Creates the op.
    pub fn new(ctx: &mut Context, tile_ty: TypedHandle<TileType>) -> Self {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![tile_ty.into()], vec![], vec![], 0);
        Self { op }
    }
}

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
    /// Creates a tile of this shape and dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if `dtype` is not a floating-point type.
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

/// Repeats a tile along the result dimensions that are not in `dims`. Dimension `i` of the
/// operand becomes dimension `dims[i]` of the result.
///
/// ```text
/// // one scale per row:  res[m, n] = s[m]
/// sb = mkt.tile_broadcast (s) <dims = [0]>
///        : (mkt.tile <[128], f32>) -> (mkt.tile <[128, 128], f32>)
/// ```
///
/// It says how a tile is indexed, not that a copy exists: a target reads the operand directly.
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
    /// Creates the op. The result has this shape and the dtype of `input`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dims` does not map `input` to `shape`.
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

    /// The result dimension of each operand dimension. Empty if the attribute is missing, which
    /// the verifier rejects for every tile that has dimensions.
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

/// One step of a reduction over the stream: combines `input` over `dims` and combines the outcome
/// with `accum`. With `add`, `res = accum + sum of input over dims`.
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
    /// Creates the op. The result has the type of `accum`.
    ///
    /// # Errors
    ///
    /// Returns an error if removing `dims` from the shape of `input` does not give that of `accum`.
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

    /// The dimensions of the input that are reduced away. Empty if the attribute is missing, which
    /// the verifier rejects.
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
