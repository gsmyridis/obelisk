//! Structured ops: a whole Task body in one op with a fixed algorithm.
//!
//! `mkt.gather_rows`, `mkt.argmax_rows`, `mkt.top_k_softmax_rows` and the ops of [`attention`](super::attention) read and write
//! HBM buffers directly. They stay as they are in Stage B. A Task computes `tile_m` rows: the one at
//! `b_coord` has the rows `[b_coord * tile_m, b_coord * tile_m + tile_m)`, fewer at the end of the
//! buffer.

use common::{DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface},
    common_traits::Verify,
    context::Context,
    derive::{op_interface, op_interface_impl, pliron_op},
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::TileSizeAttr,
    types::{CoordType, HbmBufferType},
};

// =======================================================================
// StructuredTaskOpInterface
// =======================================================================

/// What a structured op does with one HBM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmAccessKind {
    /// Reads it.
    Load,
    /// Overwrites it.
    Store,
    /// Reads it and overwrites some of it. No other `mkt.tasks` may touch the buffer.
    Update,
}

/// The part of one buffer dimension that a Task touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimFootprint {
    /// All of it, or a part that is only known at run time.
    Whole,
    /// `[coord * size, coord * size + size)`.
    Tile { coord: Value, size: i64 },
    /// Slice number `coord` of a part that is only known at run time. Slices with different
    /// numbers do not overlap. Only an [`Update`](HbmAccessKind::Update) may use it, because
    /// nothing proves that the slices cover the dimension.
    Slice { coord: Value },
}

/// The part of one buffer that a Task touches, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HbmAccess {
    pub kind: HbmAccessKind,
    pub buffer: Value,
    /// One entry per dimension of `buffer`.
    pub dims: Vec<DimFootprint>,
}

/// An op that is the whole body of a Task.
///
/// The verifier cannot see inside of such an op. It proves the Task free of races from the accesses
/// that the op reports, so every buffer operand must appear in them.
#[op_interface]
pub trait StructuredTaskOpInterface {
    /// What one Task does to HBM.
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess>;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// An access to all of `buffer`.
pub(super) fn whole(ctx: &Context, kind: HbmAccessKind, buffer: Value) -> HbmAccess {
    let rank = HbmBufferType::of_value(ctx, buffer).map_or(0, |t| t.shape().len());
    HbmAccess {
        kind,
        buffer,
        dims: vec![DimFootprint::Whole; rank],
    }
}

// =======================================================================
// GatherRowsOp (`mkt.gather_rows`)
// =======================================================================

/// Structural errors of `mkt.gather_rows`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GatherRowsErr {
    #[error("mkt.gather_rows needs 32- or 64-bit integer indices, got {dtype}")]
    IndicesDType { dtype: DType },
}

/// Copies rows of a table, such as token embeddings: `out[b, :] = table[indices[b], :]`.
///
/// The shapes are `table [V, D]`, `indices [B]` and `out [B, D]`.
#[pliron_op(
    name = "mkt.gather_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <tile_m = ` attr($gather_tile_m, $TileSizeAttr) `>`",
    attributes = (gather_tile_m: TileSizeAttr),
    operands = (table: HbmBufferType, indices: HbmBufferType, out: HbmBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct GatherRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for GatherRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            whole(ctx, HbmAccessKind::Load, self.get_operand_table(ctx)),
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_indices(ctx),
                dims: vec![rows],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![rows, DimFootprint::Whole],
            },
        ]
    }
}

impl GatherRowsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes of the buffers do not fit.
    pub fn new(
        ctx: &mut Context,
        table: Value,
        indices: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
            vec![],
            vec![table, indices, out, b_coord],
            vec![],
            0,
        );
        let this = Self { op };
        this.set_attr_gather_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The number of rows per Task.
    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_gather_tile_m(ctx)
            .expect("verified GatherRowsOp")
            .size()
    }
}

impl Verify for GatherRowsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_gather_tile_m(ctx) else {
            return verify_err!(loc, "mkt.gather_rows missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let table = HbmBufferType::of_value(ctx, self.get_operand_table(ctx))?;
        let indices = HbmBufferType::of_value(ctx, self.get_operand_indices(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        if table.shape().len() != 2 || indices.shape().len() != 1 || out.shape().len() != 2 {
            return verify_err!(loc, "mkt.gather_rows expects 2D table, 1D indices, 2D out");
        }
        if out.shape()[0] != indices.shape()[0]
            || out.shape()[1] != table.shape()[1]
            || out.dtype() != table.dtype()
        {
            return verify_err!(loc, "mkt.gather_rows buffer shape/dtype mismatch");
        }
        let dtype = indices.dtype();
        if !dtype.is_index() {
            return verify_err!(loc, GatherRowsErr::IndicesDType { dtype });
        }
        Ok(())
    }
}

// =======================================================================
// ArgmaxRowsOp (`mkt.argmax_rows`)
// =======================================================================

/// Finds the column of the largest element in each row: `out[b] = argmax(logits[b, :])`.
///
/// The shapes are `logits [B, V]` and `out [B]`. The elements of `out` are `si32`.
#[pliron_op(
    name = "mkt.argmax_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `) <tile_m = ` attr($argmax_tile_m, $TileSizeAttr) `>`",
    attributes = (argmax_tile_m: TileSizeAttr),
    operands = (logits: HbmBufferType, out: HbmBufferType, b_coord: CoordType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ArgmaxRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for ArgmaxRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_logits(ctx),
                dims: vec![rows, DimFootprint::Whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![rows],
            },
        ]
    }
}

impl ArgmaxRowsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes of the buffers do not fit.
    pub fn new(
        ctx: &mut Context,
        logits: Value,
        out: Value,
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], vec![logits, out, b_coord], vec![], 0);
        let this = Self { op };
        this.set_attr_argmax_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The number of rows per Task.
    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_argmax_tile_m(ctx)
            .expect("verified ArgmaxRowsOp")
            .size()
    }
}

impl Verify for ArgmaxRowsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_argmax_tile_m(ctx) else {
            return verify_err!(loc, "mkt.argmax_rows missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let logits = HbmBufferType::of_value(ctx, self.get_operand_logits(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        if logits.shape().len() != 2
            || out.shape() != [logits.shape()[0].clone()]
            || out.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.argmax_rows buffer shape/dtype mismatch");
        }
        Ok(())
    }
}

// =======================================================================
// TopKSoftmaxRowsOp (`mkt.top_k_softmax_rows`)
// =======================================================================

/// Finds the `k` largest elements of each row, the largest first and of equal ones the first column.
/// Stores the softmax over them in `probs`, and their columns in `indices`.
///
/// The shapes are `logits [B, V]`, `probs [B, k]` in `f32` and `indices [B, k]` in `si32`.
#[pliron_op(
    name = "mkt.top_k_softmax_rows",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <tile_m = ` attr($top_k_tile_m, $TileSizeAttr) `>`",
    attributes = (top_k_tile_m: TileSizeAttr),
    operands = (
        logits: HbmBufferType,
        probs: HbmBufferType,
        indices: HbmBufferType,
        b_coord: CoordType
    ),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct TopKSoftmaxRowsOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for TopKSoftmaxRowsOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let rows = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: self.tile_m(ctx),
        };
        let access = |kind, buffer| HbmAccess {
            kind,
            buffer,
            dims: vec![rows, DimFootprint::Whole],
        };
        vec![
            access(HbmAccessKind::Load, self.get_operand_logits(ctx)),
            access(HbmAccessKind::Store, self.get_operand_probs(ctx)),
            access(HbmAccessKind::Store, self.get_operand_indices(ctx)),
        ]
    }
}

impl TopKSoftmaxRowsOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes of the buffers do not fit.
    pub fn new(
        ctx: &mut Context,
        logits: Value,
        [probs, indices]: [Value; 2],
        b_coord: Value,
        tile_m: i64,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let operands = vec![logits, probs, indices, b_coord];
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        let this = Self { op };
        this.set_attr_top_k_tile_m(ctx, TileSizeAttr::new(tile_m));
        this.verify(ctx)?;
        Ok(this)
    }

    /// The number of rows per Task.
    pub fn tile_m(&self, ctx: &Context) -> i64 {
        self.get_attr_top_k_tile_m(ctx)
            .expect("verified TopKSoftmaxRowsOp")
            .size()
    }
}

impl Verify for TopKSoftmaxRowsOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(tile_m) = self.get_attr_top_k_tile_m(ctx) else {
            return verify_err!(loc, "mkt.top_k_softmax_rows missing tile_m attribute");
        };
        tile_m.verify(ctx)?;
        let logits = HbmBufferType::of_value(ctx, self.get_operand_logits(ctx))?;
        let probs = HbmBufferType::of_value(ctx, self.get_operand_probs(ctx))?;
        let indices = HbmBufferType::of_value(ctx, self.get_operand_indices(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        let fits = match (logits.shape(), probs.shape()) {
            ([rows, Dim::Static(cols)], [out_rows, Dim::Static(k)]) => {
                rows == out_rows && k <= cols
            }
            _ => false,
        };
        if !fits
            || indices.shape() != probs.shape()
            || !logits.dtype().is_float()
            || probs.dtype() != DType::F32
            || indices.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.top_k_softmax_rows buffer shape/dtype mismatch");
        }
        Ok(())
    }
}

// =======================================================================
// ArgmaxPartOp (`mkt.argmax_part`)
// =======================================================================

/// One part of an `mkt.argmax_rows` with `tile_m = 1`: scans a slice of a row's columns and writes
/// its best value and column index to `partial_vals[b, part]` and `partial_idxs[b, part]`.
#[pliron_op(
    name = "mkt.argmax_part",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `, ` $4 `)`",
    operands = (
        logits: HbmBufferType,
        partial_vals: HbmBufferType,
        partial_idxs: HbmBufferType,
        b_coord: CoordType,
        part_coord: CoordType
    ),
    interfaces = [NOpdsInterface<5>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ArgmaxPartOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for ArgmaxPartOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let row = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: 1,
        };
        let part = self.get_operand_part_coord(ctx);
        let one_part = DimFootprint::Tile {
            coord: part,
            size: 1,
        };
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_logits(ctx),
                dims: vec![row, DimFootprint::Slice { coord: part }],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_partial_vals(ctx),
                dims: vec![row, one_part],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_partial_idxs(ctx),
                dims: vec![row, one_part],
            },
        ]
    }
}

impl ArgmaxPartOp {
    /// Creates the op and verifies its buffer shapes and dtypes.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer shapes or dtypes do not match.
    pub fn new(
        ctx: &mut Context,
        logits: Value,
        partial_vals: Value,
        partial_idxs: Value,
        b_coord: Value,
        part_coord: Value,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
            vec![],
            vec![logits, partial_vals, partial_idxs, b_coord, part_coord],
            vec![],
            0,
        );
        let this = Self { op };
        this.verify(ctx)?;
        Ok(this)
    }
}

impl Verify for ArgmaxPartOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let logits = HbmBufferType::of_value(ctx, self.get_operand_logits(ctx))?;
        let vals = HbmBufferType::of_value(ctx, self.get_operand_partial_vals(ctx))?;
        let idxs = HbmBufferType::of_value(ctx, self.get_operand_partial_idxs(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_part_coord(ctx))?;
        if logits.shape().len() != 2
            || vals.shape().len() != 2
            || idxs.shape() != vals.shape()
            || vals.shape()[0] != logits.shape()[0]
            || vals.dtype() != DType::F32
            || idxs.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.argmax_part buffer shape/dtype mismatch");
        }
        Ok(())
    }
}

// =======================================================================
// ArgmaxMergeOp (`mkt.argmax_merge`)
// =======================================================================

/// Combines the partial `(value, index)` results of an `mkt.argmax_part` family for one row into
/// `out[b]`, breaking ties toward the lower column index.
#[pliron_op(
    name = "mkt.argmax_merge",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `)`",
    operands = (
        partial_vals: HbmBufferType,
        partial_idxs: HbmBufferType,
        out: HbmBufferType,
        b_coord: CoordType
    ),
    interfaces = [NOpdsInterface<4>, NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct ArgmaxMergeOp;

#[op_interface_impl]
impl StructuredTaskOpInterface for ArgmaxMergeOp {
    fn hbm_accesses(&self, ctx: &Context) -> Vec<HbmAccess> {
        let row = DimFootprint::Tile {
            coord: self.get_operand_b_coord(ctx),
            size: 1,
        };
        vec![
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_partial_vals(ctx),
                dims: vec![row, DimFootprint::Whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Load,
                buffer: self.get_operand_partial_idxs(ctx),
                dims: vec![row, DimFootprint::Whole],
            },
            HbmAccess {
                kind: HbmAccessKind::Store,
                buffer: self.get_operand_out(ctx),
                dims: vec![row],
            },
        ]
    }
}

impl ArgmaxMergeOp {
    /// Creates the op and verifies its buffer shapes and dtypes.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer shapes or dtypes do not match.
    pub fn new(
        ctx: &mut Context,
        partial_vals: Value,
        partial_idxs: Value,
        out: Value,
        b_coord: Value,
    ) -> Result<Self> {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
            vec![],
            vec![partial_vals, partial_idxs, out, b_coord],
            vec![],
            0,
        );
        let this = Self { op };
        this.verify(ctx)?;
        Ok(this)
    }
}

impl Verify for ArgmaxMergeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let vals = HbmBufferType::of_value(ctx, self.get_operand_partial_vals(ctx))?;
        let idxs = HbmBufferType::of_value(ctx, self.get_operand_partial_idxs(ctx))?;
        let out = HbmBufferType::of_value(ctx, self.get_operand_out(ctx))?;
        let _ = CoordType::of_value(ctx, self.get_operand_b_coord(ctx))?;
        if vals.shape().len() != 2
            || idxs.shape() != vals.shape()
            || out.shape() != [vals.shape()[0].clone()]
            || vals.dtype() != DType::F32
            || idxs.dtype() != DType::SI32
            || out.dtype() != DType::SI32
        {
            return verify_err!(loc, "mkt.argmax_merge buffer shape/dtype mismatch");
        }
        Ok(())
    }
}
