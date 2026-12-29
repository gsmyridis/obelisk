//! The ops that move tiles between HBM and the chip.
//!
//! | | Stage A | Stage B |
//! | --- | --- | --- |
//! | HBM to chip | `mkt.load_tile` | `mkt.load_async` |
//! | chip to HBM | `mkt.store_tile` | `mkt.store_async` |
//! | one index of HBM to a coordinate | `mkt.read_index` | `mkt.read_index` |
//!
//! The Stage A ops finish before the next op runs and move tile values. The Stage B ops only start
//! a transfer to or from an SMEM page, and return a token for it.

use common::{DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::{NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{Typed, TypedHandle},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{DimTileOffset, TileOffsetAttr},
    ops::coords::verify_coords,
    types::{CoordType, HbmBufferType, PageType, TileType, TokenType},
};

// Shared by all ops of this file. The op macro would define them once per op.
pliron::dict_key!(ATTR_KEY_OFFSET, "offset");

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of the transfer ops.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TransferErr {
    #[error("{op_name} expected mkt.gbuffer operand")]
    ExpectedBuffer { op_name: String },
    #[error("{op_name} expected mkt.tile operand")]
    ExpectedTile { op_name: String },
    #[error("{op_name} expected mkt.page operand")]
    ExpectedPage { op_name: String },
    #[error("{op_name} output page type must equal input page type")]
    PageTypeChanged { op_name: String },
    #[error("{op_name} is missing its offset")]
    MissingOffset { op_name: String },
    #[error("{op_name} dtype mismatch: buffer is {buffer}, tile is {tile}")]
    DTypeMismatch {
        op_name: String,
        buffer: DType,
        tile: DType,
    },
    #[error(
        "{op_name} tile shape {tile_shape:?} does not match its offset, which says {extents:?}"
    )]
    TileShapeMismatch {
        op_name: String,
        tile_shape: Vec<i64>,
        extents: Vec<Dim>,
    },
    #[error("mkt.read_index reads one 32- or 64-bit integer, got a tile of the buffer")]
    NotOneIndex,
}

// =======================================================================
// What the Ops Share
// =======================================================================

/// Implements the accessors of a transfer whose operand `$buffer` is the HBM buffer and whose
/// coordinates start at operand `$coords`.
macro_rules! impl_transfer_accessors {
    ($op:ident, buffer = $buffer:literal, coords = $coords:literal) => {
        impl $op {
            /// Where the tile starts in the buffer.
            ///
            /// # Panics
            ///
            /// Panics if the op has no offset, which its verifier rejects.
            pub fn offset(&self, ctx: &Context) -> TileOffsetAttr {
                let offset = self.get_attr_offset(ctx);
                offset.expect("a verified transfer has an offset")
            }

            fn get_attr_offset(&self, ctx: &Context) -> Option<TileOffsetAttr> {
                let op = self.get_operation().deref(ctx);
                op.attributes.get(&ATTR_KEY_OFFSET).cloned()
            }

            fn set_attr_offset(&self, ctx: &mut Context, offset: TileOffsetAttr) {
                let mut op = self.get_operation().deref_mut(ctx);
                op.attributes.set(ATTR_KEY_OFFSET.clone(), offset);
            }

            /// The HBM buffer.
            pub fn buffer(&self, ctx: &Context) -> Value {
                self.get_operation().deref(ctx).get_operand($buffer)
            }

            /// The coordinates that [`offset`](Self::offset) refers to.
            pub fn coord_operands(&self, ctx: &Context) -> Vec<Value> {
                let op = self.get_operation().deref(ctx);
                op.operands().skip($coords).collect()
            }
        }
    };
}

/// Checks that a tile of this shape and dtype, at `offset`, fits `buffer`. The tile has one
/// dimension per entry of `offset` that is not a single element.
fn verify_buffer_tile(
    ctx: &Context,
    op: Ptr<Operation>,
    buffer: Value,
    (tile_shape, tile_dtype): (&[i64], DType),
    coords: &[Value],
    offset: Option<TileOffsetAttr>,
) -> Result<()> {
    let loc = op.deref(ctx).loc().clone();
    let op_name = Operation::get_opid(op, ctx).to_string();
    let Ok(buffer_ty) = HbmBufferType::of_value(ctx, buffer) else {
        return verify_err!(loc, TransferErr::ExpectedBuffer { op_name });
    };
    if buffer_ty.dtype() != tile_dtype {
        return verify_err!(
            loc,
            TransferErr::DTypeMismatch {
                op_name,
                buffer: buffer_ty.dtype(),
                tile: tile_dtype,
            }
        );
    }
    let Some(offset) = offset else {
        return verify_err!(loc, TransferErr::MissingOffset { op_name });
    };
    offset.verify(ctx)?;
    let entries = offset.entries().iter().map(|entry| match *entry {
        DimTileOffset::Scaled { arg_idx, .. } | DimTileOffset::Index { arg_idx } => Some(arg_idx),
        DimTileOffset::Zero | DimTileOffset::All => None,
    });
    verify_coords(ctx, op, coords, entries, buffer_ty.shape().len())?;

    let extents = offset.entries().iter().zip(buffer_ty.shape());
    let extents = extents.filter_map(|(entry, dim)| match *entry {
        DimTileOffset::Scaled { stride, .. } => Some(Dim::Static(stride)),
        DimTileOffset::Index { .. } | DimTileOffset::Zero => None,
        DimTileOffset::All => Some(dim.clone()),
    });
    let extents: Vec<Dim> = extents.collect();
    if !tile_shape
        .iter()
        .map(|&n| Dim::Static(n))
        .eq(extents.iter().cloned())
    {
        return verify_err!(
            loc,
            TransferErr::TileShapeMismatch {
                op_name,
                tile_shape: tile_shape.to_vec(),
                extents,
            }
        );
    }
    Ok(())
}

// =======================================================================
// ReadIndexOp (`mkt.read_index`)
// =======================================================================

/// Reads one element of an integer buffer, as the position of a load in another buffer. Operands:
/// buffer, coordinates.
///
/// ```text
/// e = mkt.read_index (ids, b, s) <offset = [c0, c1]> : mkt.coord ;
/// w = mkt.load_tile (experts, e, k, n) <offset = [c0, c1 * 64, c2 * 128]> : ...
/// ```
///
/// Its value is not known before the graph runs. So the verifier takes a load at this position for
/// one of the whole dimension, and rejects any other use of it.
#[pliron_op(
    name = "mkt.read_index",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `> : ` type($0)",
    results = (index: CoordType),
    interfaces = [OneResultInterface],
)]
#[derive(Debug)]
pub struct ReadIndexOp;

impl_transfer_accessors!(ReadIndexOp, buffer = 0, coords = 1);

impl ReadIndexOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `buffer` does not hold integers, or `offset` does not select one of them.
    pub fn new(
        ctx: &mut Context,
        buffer: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let operands = [buffer].into_iter().chain(coords).collect();
        let results = vec![CoordType::get(ctx).into()];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        let read = Self { op };
        read.set_attr_offset(ctx, offset);
        read.verify(ctx)?;
        Ok(read)
    }
}

impl Verify for ReadIndexOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation();
        let dtype = match op.deref(ctx).operands().next() {
            Some(buffer) => HbmBufferType::of_value(ctx, buffer).map(|ty| ty.dtype()),
            None => {
                let op_name = Operation::get_opid(op, ctx).to_string();
                return verify_err!(self.loc(ctx), TransferErr::ExpectedBuffer { op_name });
            }
        }?;
        let offset = self.get_attr_offset(ctx);
        let is_one = |entry: &DimTileOffset| {
            matches!(entry, DimTileOffset::Index { .. } | DimTileOffset::Zero)
        };
        if !dtype.is_index() || offset.iter().any(|o| !o.entries().iter().all(is_one)) {
            return verify_err!(self.loc(ctx), TransferErr::NotOneIndex);
        }
        let coords = self.coord_operands(ctx);
        verify_buffer_tile(ctx, op, self.buffer(ctx), (&[], dtype), &coords, offset)
    }
}

// =======================================================================
// Stage A: LoadTileOp (`mkt.load_tile`) and StoreTileOp (`mkt.store_tile`)
// =======================================================================

/// Loads one tile of an HBM buffer. What lies outside of the buffer is filled with zeros. Operands:
/// buffer, coordinates.
///
/// ```text
/// a = mkt.load_tile (x, i, k) <offset = [c0 * 128, c1 * 64]> : mkt.tile <[128, 64], f16>
/// ```
#[pliron_op(
    name = "mkt.load_tile",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `> : ` type($0)",
    results = (tile: TileType),
    interfaces = [OneResultInterface],
)]
#[derive(Debug)]
pub struct LoadTileOp;

impl_transfer_accessors!(LoadTileOp, buffer = 0, coords = 1);

impl LoadTileOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `tile_ty` or `offset` does not fit the buffer.
    pub fn new(
        ctx: &mut Context,
        buffer: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
        tile_ty: TypedHandle<TileType>,
    ) -> Result<Self> {
        let operands = [buffer].into_iter().chain(coords).collect();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![tile_ty.into()], operands, vec![], 0);
        let load = Self { op };
        load.set_attr_offset(ctx, offset);
        load.verify(ctx)?;
        Ok(load)
    }
}

impl Verify for LoadTileOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation();
        if op.deref(ctx).get_num_operands() == 0 {
            let op_name = Operation::get_opid(op, ctx).to_string();
            return verify_err!(self.loc(ctx), TransferErr::ExpectedBuffer { op_name });
        }
        let tile = TileType::of_value(ctx, self.get_result_tile(ctx))?;
        verify_buffer_tile(
            ctx,
            op,
            self.buffer(ctx),
            (tile.shape(), tile.dtype()),
            &self.coord_operands(ctx),
            self.get_attr_offset(ctx),
        )
    }
}

/// Stores one tile into an HBM buffer. Operands: tile, buffer, coordinates.
///
/// ```text
/// mkt.store_tile (t, y, i, j) <offset = [c0 * 128, c1 * 128]>
/// ```
#[pliron_op(
    name = "mkt.store_tile",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `>`",
    interfaces = [NResultsInterface<0>],
)]
#[derive(Debug)]
pub struct StoreTileOp;

impl_transfer_accessors!(StoreTileOp, buffer = 1, coords = 2);

impl StoreTileOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `tile` or `offset` does not fit the buffer.
    pub fn new(
        ctx: &mut Context,
        tile: Value,
        buffer: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let operands = [tile, buffer].into_iter().chain(coords).collect();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 0);
        let store = Self { op };
        store.set_attr_offset(ctx, offset);
        store.verify(ctx)?;
        Ok(store)
    }

    /// The tile to store.
    pub fn tile(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

impl Verify for StoreTileOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation();
        let op_name = Operation::get_opid(op, ctx).to_string();
        if op.deref(ctx).get_num_operands() < 2 {
            return verify_err!(self.loc(ctx), TransferErr::ExpectedBuffer { op_name });
        }
        let Ok(tile) = TileType::of_value(ctx, self.tile(ctx)) else {
            return verify_err!(self.loc(ctx), TransferErr::ExpectedTile { op_name });
        };
        verify_buffer_tile(
            ctx,
            op,
            self.buffer(ctx),
            (tile.shape(), tile.dtype()),
            &self.coord_operands(ctx),
            self.get_attr_offset(ctx),
        )
    }
}

// =======================================================================
// Stage B: LoadAsyncOp (`mkt.load_async`) and StoreAsyncOp (`mkt.store_async`)
// =======================================================================

/// Starts loading one tile of an HBM buffer into an SMEM page. What lies outside of the buffer is
/// filled with zeros. Operands: buffer, page, coordinates.
///
/// Returns the page, which is still being written, and the token of the transfer.
///
/// ```text
/// p1, tok = mkt.load_async (x, p0, i, k) <offset = [c0 * 128, c1 * 64]>
///             : (mkt.page <[128, 64], f16>, mkt.token )
/// ```
#[pliron_op(
    name = "mkt.load_async",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `> : (` type($0) `, ` type($1) `)`",
    results = (page: PageType, token: TokenType),
    interfaces = [NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct LoadAsyncOp;

impl_transfer_accessors!(LoadAsyncOp, buffer = 0, coords = 2);

impl LoadAsyncOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` or `offset` does not fit the buffer.
    pub fn new(
        ctx: &mut Context,
        buffer: Value,
        page: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let results = vec![page.get_type(ctx), TokenType::get(ctx).into()];
        let operands = [buffer, page].into_iter().chain(coords).collect();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        let load = Self { op };
        load.set_attr_offset(ctx, offset);
        load.verify(ctx)?;
        Ok(load)
    }

    /// The page to fill.
    pub fn page(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }
}

impl Verify for LoadAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation();
        verify_page_transfer(ctx, op, 1, self.get_result_page(ctx))?;
        let page = PageType::of_value(ctx, self.page(ctx))?;
        verify_buffer_tile(
            ctx,
            op,
            self.buffer(ctx),
            (page.shape(), page.dtype()),
            &self.coord_operands(ctx),
            self.get_attr_offset(ctx),
        )
    }
}

/// Starts storing an SMEM page into an HBM buffer. Operands: page, buffer, coordinates.
///
/// Returns the page, which is still being read, and the token of the transfer.
#[pliron_op(
    name = "mkt.store_async",
    format = "`(` operands(CharSpace(`,`)) `) <offset = ` attr($offset, $TileOffsetAttr) `> : (` type($0) `, ` type($1) `)`",
    results = (page: PageType, token: TokenType),
    interfaces = [NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct StoreAsyncOp;

impl_transfer_accessors!(StoreAsyncOp, buffer = 1, coords = 2);

impl StoreAsyncOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` or `offset` does not fit the buffer.
    pub fn new(
        ctx: &mut Context,
        page: Value,
        buffer: Value,
        coords: Vec<Value>,
        offset: TileOffsetAttr,
    ) -> Result<Self> {
        let results = vec![page.get_type(ctx), TokenType::get(ctx).into()];
        let operands = [page, buffer].into_iter().chain(coords).collect();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        let store = Self { op };
        store.set_attr_offset(ctx, offset);
        store.verify(ctx)?;
        Ok(store)
    }

    /// The page to store.
    pub fn page(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

impl Verify for StoreAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation();
        verify_page_transfer(ctx, op, 0, self.get_result_page(ctx))?;
        let page = PageType::of_value(ctx, self.page(ctx))?;
        verify_buffer_tile(
            ctx,
            op,
            self.buffer(ctx),
            (page.shape(), page.dtype()),
            &self.coord_operands(ctx),
            self.get_attr_offset(ctx),
        )
    }
}

/// Checks that operand `page_idx` is a page and that `out_page`, its new name, has the same type.
fn verify_page_transfer(
    ctx: &Context,
    op: Ptr<Operation>,
    page_idx: usize,
    out_page: Value,
) -> Result<()> {
    let op_ref = op.deref(ctx);
    let loc = op_ref.loc().clone();
    let op_name = Operation::get_opid(op, ctx).to_string();
    if op_ref.get_num_operands() < 2 {
        return verify_err!(loc, TransferErr::ExpectedPage { op_name });
    }
    let page = op_ref.get_operand(page_idx);
    if PageType::of_value(ctx, page).is_err() {
        return verify_err!(loc, TransferErr::ExpectedPage { op_name });
    }
    if out_page.get_type(ctx) != page.get_type(ctx) {
        return verify_err!(loc, TransferErr::PageTypeChanged { op_name });
    }
    Ok(())
}
