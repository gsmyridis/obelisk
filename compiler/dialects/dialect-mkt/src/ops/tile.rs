//! Stage A (unspecialized) HBM tile transfers and on-chip tile math operations:
//! `mkt.load_tile`, `mkt.store_tile`, `mkt.tile_zero`, `mkt.mma`,
//! `mkt.tile_cast`, and `mkt.tile_relu`.

use common::{DType, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{OobFill, OobFillAttr, TileOffsetAttr, TileOffsetEntry},
    ops::{ATTR_KEY_OFFSET, ATTR_KEY_OOB},
    types::{CoordType, GBufferType, TileType},
};

// =======================================================================
// Errors
// =======================================================================

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TileOpErr {
    #[error("{op_name} expected mkt.gbuffer operand")]
    ExpectedGBuf { op_name: &'static str },
    #[error("{op_name} expected mkt.tile operand")]
    ExpectedTile { op_name: &'static str },
    #[error("{op_name} coordinate operand {index} must have type mkt.coord")]
    NonCoordOperand { op_name: &'static str, index: usize },
    #[error("{op_name} dtype mismatch: buffer is {buf_dtype}, tile is {tile_dtype}")]
    BufferTileDTypeMismatch {
        op_name: &'static str,
        buf_dtype: DType,
        tile_dtype: DType,
    },
    #[error("{op_name} offset rank ({offset_rank}) does not match gbuf rank ({buf_rank})")]
    OffsetRankMismatch {
        op_name: &'static str,
        offset_rank: usize,
        buf_rank: usize,
    },
    #[error("{op_name} offset entry references c{arg_idx}, out of bounds for {num_coords} coords")]
    OffsetCoordOutOfBounds {
        op_name: &'static str,
        arg_idx: usize,
        num_coords: usize,
    },
    #[error("{op_name} tile shape {tile_shape:?} does not match scaled offset strides {strides:?}")]
    OffsetTileShapeMismatch {
        op_name: &'static str,
        tile_shape: Vec<i64>,
        strides: Vec<i64>,
    },
    #[error(
        "mkt.mma operands must be 2D tiles [M, K] x [K, N] + [M, N], got {lhs:?} x {rhs:?} + {acc:?}"
    )]
    InvalidMmaShapes {
        lhs: Vec<i64>,
        rhs: Vec<i64>,
        acc: Vec<i64>,
    },
    #[error("mkt.mma lhs/rhs dtypes must match ({lhs} vs {rhs})")]
    MmaInputDTypeMismatch { lhs: DType, rhs: DType },
    #[error("mkt.mma result type must equal accumulator type")]
    MmaResultMismatch,
    #[error("mkt.tile_cast input and result shapes must match ({input:?} vs {output:?})")]
    CastShapeMismatch { input: Vec<i64>, output: Vec<i64> },
    #[error("mkt.tile_relu result type must equal input type")]
    ReluTypeMismatch,
}

/// Shared verifier for structured HBM tile slice offset attributes (`load_tile`,
/// `store_tile`, `load_async`, `store_async`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_gbuf_slice(
    ctx: &Context,
    loc: pliron::location::Location,
    op_name: &'static str,
    gbuf_val: Value,
    tile_shape: &[i64],
    tile_dtype: DType,
    coords: &[Value],
    offset: Option<&TileOffsetAttr>,
) -> Result<()> {
    let Ok(gbuf_ty) = GBufferType::of_value(ctx, gbuf_val) else {
        return verify_err!(loc, TileOpErr::ExpectedGBuf { op_name });
    };
    let buf_rank = gbuf_ty.rank();
    let buf_dtype = gbuf_ty.dtype();
    drop(gbuf_ty);

    if buf_dtype != tile_dtype {
        return verify_err!(
            loc,
            TileOpErr::BufferTileDTypeMismatch {
                op_name,
                buf_dtype,
                tile_dtype,
            }
        );
    }

    let coord_ty: TypeHandle = CoordType::get(ctx).into();
    for (index, &c) in coords.iter().enumerate() {
        if c.get_type(ctx) != coord_ty {
            return verify_err!(loc, TileOpErr::NonCoordOperand { op_name, index });
        }
    }

    let Some(offset) = offset else {
        return verify_err!(
            loc,
            TileOpErr::OffsetRankMismatch {
                op_name,
                offset_rank: 0,
                buf_rank,
            }
        );
    };
    offset.verify(ctx)?;
    if offset.entries().len() != buf_rank {
        return verify_err!(
            loc,
            TileOpErr::OffsetRankMismatch {
                op_name,
                offset_rank: offset.entries().len(),
                buf_rank,
            }
        );
    }

    let mut strides = Vec::new();
    for &e in offset.entries() {
        if let TileOffsetEntry::Scaled { arg_idx, stride } = e {
            if arg_idx >= coords.len() {
                return verify_err!(
                    loc,
                    TileOpErr::OffsetCoordOutOfBounds {
                        op_name,
                        arg_idx,
                        num_coords: coords.len(),
                    }
                );
            }
            strides.push(stride);
        }
    }
    if tile_shape != strides.as_slice() {
        return verify_err!(
            loc,
            TileOpErr::OffsetTileShapeMismatch {
                op_name,
                tile_shape: tile_shape.to_vec(),
                strides,
            }
        );
    }
    Ok(())
}

// =======================================================================
// LoadTileOp (`mkt.load_tile`) & StoreTileOp (`mkt.store_tile`)
// =======================================================================

/// Stage-A synchronous HBM→tile load (`mkt.load_tile`).
///
/// Replaced by `ch_acquire` + `load_async` + `ch_push_async` in `@loader`
/// during `WarpSpecialize`.
#[pliron_op(
    name = "mkt.load_tile",
    format = "`(` operands(CharSpace(`,`)) `) ` attr($offset, $TileOffsetAttr) ` ` attr($oob, $OobFillAttr) ` : ` type($0)",
    results = (tile: TileType),
    interfaces = [OneResultInterface],
)]
#[derive(Debug)]
pub struct LoadTileOp;

impl LoadTileOp {
    pub fn new(
        ctx: &mut Context,
        gbuf: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
        oob: OobFill,
        tile_ty: TypedHandle<TileType>,
    ) -> Result<Self> {
        let mut operands = Vec::with_capacity(1 + coords.len());
        operands.push(gbuf);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![tile_ty.into()],
            operands,
            vec![],
            0,
        );
        let load = Self { op };
        load.set_attr_offset(ctx, offset);
        load.set_attr_oob(ctx, OobFillAttr::new(oob));
        load.verify(ctx)?;
        Ok(load)
    }

    pub fn get_attr_offset(&self, ctx: &Context) -> Option<TileOffsetAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<TileOffsetAttr>(&ATTR_KEY_OFFSET)
            .cloned()
    }

    pub fn set_attr_offset(&self, ctx: &mut Context, offset: TileOffsetAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_OFFSET.clone(), offset);
    }

    pub fn get_attr_oob(&self, ctx: &Context) -> Option<OobFillAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<OobFillAttr>(&ATTR_KEY_OOB)
            .cloned()
    }

    pub fn set_attr_oob(&self, ctx: &mut Context, oob: OobFillAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_OOB.clone(), oob);
    }

    pub fn gbuf(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        let op_ref = self.get_operation().deref(ctx);
        (1..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    }
}

impl Verify for LoadTileOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        if op_ref.get_num_operands() == 0 {
            return verify_err!(
                loc,
                TileOpErr::ExpectedGBuf {
                    op_name: "mkt.load_tile"
                }
            );
        }
        let gbuf = op_ref.get_operand(0);
        let coords: Vec<Value> = (1..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect();
        drop(op_ref);

        let (tile_shape, tile_dtype) = {
            let t = TileType::of_value(ctx, self.get_result_tile(ctx))?;
            (t.shape().to_vec(), t.dtype())
        };
        let offset = self.get_attr_offset(ctx);
        verify_gbuf_slice(
            ctx,
            loc,
            "mkt.load_tile",
            gbuf,
            &tile_shape,
            tile_dtype,
            &coords,
            offset.as_ref(),
        )
    }
}

/// Stage-A synchronous tile→HBM store (`mkt.store_tile`).
///
/// Replaced by `write_page` + `ch_push` in `@consumer` and `ch_pop` +
/// `store_async` + `wait` + `ch_release` in `@storer` during `WarpSpecialize`.
#[pliron_op(
    name = "mkt.store_tile",
    format = "`(` operands(CharSpace(`,`)) `) ` attr($offset, $TileOffsetAttr)",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct StoreTileOp;

impl StoreTileOp {
    pub fn new(
        ctx: &mut Context,
        tile: Value,
        gbuf: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let mut operands = Vec::with_capacity(2 + coords.len());
        operands.push(tile);
        operands.push(gbuf);
        operands.extend(coords);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        let store = Self { op };
        store.set_attr_offset(ctx, offset);
        store.verify(ctx)?;
        Ok(store)
    }

    pub fn get_attr_offset(&self, ctx: &Context) -> Option<TileOffsetAttr> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<TileOffsetAttr>(&ATTR_KEY_OFFSET)
            .cloned()
    }

    pub fn set_attr_offset(&self, ctx: &mut Context, offset: TileOffsetAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_OFFSET.clone(), offset);
    }

    pub fn tile(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn gbuf(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
        let op_ref = self.get_operation().deref(ctx);
        (2..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect()
    }
}

impl Verify for StoreTileOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        if op_ref.get_num_operands() < 2 {
            return verify_err!(
                loc,
                TileOpErr::ExpectedGBuf {
                    op_name: "mkt.store_tile"
                }
            );
        }
        let tile = op_ref.get_operand(0);
        let gbuf = op_ref.get_operand(1);
        let coords: Vec<Value> = (2..op_ref.get_num_operands())
            .map(|i| op_ref.get_operand(i))
            .collect();
        drop(op_ref);

        let Ok(t) = TileType::of_value(ctx, tile) else {
            return verify_err!(
                loc,
                TileOpErr::ExpectedTile {
                    op_name: "mkt.store_tile"
                }
            );
        };
        let (tile_shape, tile_dtype) = (t.shape().to_vec(), t.dtype());
        drop(t);

        let offset = self.get_attr_offset(ctx);
        verify_gbuf_slice(
            ctx,
            loc,
            "mkt.store_tile",
            gbuf,
            &tile_shape,
            tile_dtype,
            &coords,
            offset.as_ref(),
        )
    }
}

// =======================================================================
// On-Chip Tile Math Ops (`tile_zero`, `mma`, `tile_cast`, `tile_relu`)
// =======================================================================

/// Zero-initialized accumulator tile (`mkt.tile_zero`).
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
    pub fn new(ctx: &mut Context, tile_ty: TypedHandle<TileType>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![tile_ty.into()],
            vec![],
            vec![],
            0,
        );
        Self { op }
    }
}

/// Shared 2D MMA shape/dtype validator for `mkt.mma` and `mkt.mma_async`.
pub(crate) fn verify_mma_shapes_and_dtypes(
    loc: pliron::location::Location,
    lhs_shape: &[i64],
    lhs_dtype: DType,
    rhs_shape: &[i64],
    rhs_dtype: DType,
    acc_shape: &[i64],
) -> Result<()> {
    if lhs_dtype != rhs_dtype {
        return verify_err!(
            loc,
            TileOpErr::MmaInputDTypeMismatch {
                lhs: lhs_dtype,
                rhs: rhs_dtype,
            }
        );
    }
    if lhs_shape.len() != 2
        || rhs_shape.len() != 2
        || acc_shape.len() != 2
        || lhs_shape[0] != acc_shape[0]
        || lhs_shape[1] != rhs_shape[0]
        || rhs_shape[1] != acc_shape[1]
    {
        return verify_err!(
            loc,
            TileOpErr::InvalidMmaShapes {
                lhs: lhs_shape.to_vec(),
                rhs: rhs_shape.to_vec(),
                acc: acc_shape.to_vec(),
            }
        );
    }
    Ok(())
}

/// Stage-A tiled matrix multiply-accumulate: `res = lhs @ rhs + accum`.
#[pliron_op(
    name = "mkt.mma",
    format = "`(` $0 `, ` $1 `, ` $2 `) : ` type($0)",
    operands = (lhs: TileType, rhs: TileType, accum: TileType),
    results = (res: TileType),
    interfaces = [NOpdsInterface<3>, OneResultInterface],
)]
#[derive(Debug)]
pub struct MmaOp;

impl MmaOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Result<Self> {
        let res_ty = accum.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![res_ty],
            vec![lhs, rhs, accum],
            vec![],
            0,
        );
        let mma = Self { op };
        mma.verify(ctx)?;
        Ok(mma)
    }
}

impl Verify for MmaOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let lhs = self.get_operand_lhs(ctx);
        let rhs = self.get_operand_rhs(ctx);
        let acc = self.get_operand_accum(ctx);
        let res = self.get_result_res(ctx);

        if res.get_type(ctx) != acc.get_type(ctx) {
            return verify_err!(loc, TileOpErr::MmaResultMismatch);
        }
        let (ls, ld) = {
            let t = TileType::of_value(ctx, lhs)?;
            (t.shape().to_vec(), t.dtype())
        };
        let (rs, rd) = {
            let t = TileType::of_value(ctx, rhs)?;
            (t.shape().to_vec(), t.dtype())
        };
        let as_ = TileType::of_value(ctx, acc)?.shape().to_vec();
        verify_mma_shapes_and_dtypes(loc, &ls, ld, &rs, rd, &as_)
    }
}

/// Elementwise dtype conversion on an on-chip tile (`mkt.tile_cast`).
#[pliron_op(
    name = "mkt.tile_cast",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct TileCastOp;

impl TileCastOp {
    pub fn new(ctx: &mut Context, input: Value, dst_dtype: DType) -> Result<Self> {
        let shape = TileType::of_value(ctx, input)?.shape().to_vec();
        let res_ty = TileType::get(ctx, shape, dst_dtype);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![res_ty.into()],
            vec![input],
            vec![],
            0,
        );
        let cast = Self { op };
        cast.verify(ctx)?;
        Ok(cast)
    }
}

impl Verify for TileCastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let in_shape = TileType::of_value(ctx, self.get_operand_input(ctx))?
            .shape()
            .to_vec();
        let out_shape = TileType::of_value(ctx, self.get_result_res(ctx))?
            .shape()
            .to_vec();
        if in_shape != out_shape {
            return verify_err!(
                self.loc(ctx),
                TileOpErr::CastShapeMismatch {
                    input: in_shape,
                    output: out_shape,
                }
            );
        }
        Ok(())
    }
}

/// Elementwise ReLU on an on-chip tile (`mkt.tile_relu`).
#[pliron_op(
    name = "mkt.tile_relu",
    format = "`(` $0 `) : ` type($0)",
    operands = (input: TileType),
    results = (res: TileType),
    interfaces = [NOpdsInterface<1>, OneResultInterface],
)]
#[derive(Debug)]
pub struct TileReluOp;

impl TileReluOp {
    pub fn new(ctx: &mut Context, input: Value) -> Result<Self> {
        let ty = input.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ty],
            vec![input],
            vec![],
            0,
        );
        let relu = Self { op };
        relu.verify(ctx)?;
        Ok(relu)
    }
}

impl Verify for TileReluOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let in_ty = self.get_operand_input(ctx).get_type(ctx);
        let out_ty = self.get_result_res(ctx).get_type(ctx);
        if in_ty != out_ty {
            return verify_err!(self.loc(ctx), TileOpErr::ReluTypeMismatch);
        }
        Ok(())
    }
}

#[allow(dead_code)]
pub(crate) fn is_tile_op(ctx: &Context, op: Ptr<Operation>) -> bool {
    Operation::is_op::<LoadTileOp>(op, ctx)
        || Operation::is_op::<StoreTileOp>(op, ctx)
        || Operation::is_op::<TileZeroOp>(op, ctx)
        || Operation::is_op::<MmaOp>(op, ctx)
        || Operation::is_op::<TileCastOp>(op, ctx)
        || Operation::is_op::<TileReluOp>(op, ctx)
}
