//! What a role does with a page it owns, and with the token of an operation it started:
//! `mkt.read_page`, `mkt.write_page` and `mkt.wait`.

use common::TypeExt;
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::types::{PageType, TileType, TokenType};

// =======================================================================
// Errors
// =======================================================================

/// Type errors of `mkt.read_page`, `mkt.write_page` and `mkt.wait`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PageOpErr {
    #[error("{op_name} output page type must equal input page type")]
    PageTypeChanged { op_name: String },
    #[error("{op_name} tile shape/dtype must match page shape/dtype")]
    TilePageMismatch { op_name: String },
    #[error("mkt.wait operand 0 must have type mkt.token")]
    WaitMissingToken,
    #[error("mkt.wait carried operand {index} cannot be an mkt.token")]
    WaitCarriesToken { index: usize },
    #[error("mkt.wait result types must match carried operand types 1-to-1")]
    WaitResultMismatch,
}

/// Checks that `tile` fits `page` and that `out_page`, the page's new name, has the same type.
fn verify_tile_in_page(
    ctx: &Context,
    op: &dyn Op,
    page: Value,
    out_page: Value,
    tile: Value,
) -> Result<()> {
    let op_name = Operation::get_opid(op.get_operation(), ctx).to_string();
    if out_page.get_type(ctx) != page.get_type(ctx) {
        return verify_err!(op.loc(ctx), PageOpErr::PageTypeChanged { op_name });
    }
    let page = PageType::of_value(ctx, page)?;
    let tile = TileType::of_value(ctx, tile)?;
    if tile.shape() != page.shape() || tile.dtype() != page.dtype() {
        return verify_err!(op.loc(ctx), PageOpErr::TilePageMismatch { op_name });
    }
    Ok(())
}

// =======================================================================
// ReadPageOp (`mkt.read_page`) and WritePageOp (`mkt.write_page`)
// =======================================================================

/// Reads a page as a tile, for math other than the MMA.
///
/// Returns the page and the tile. An MMA may read the page at the same time. The tile is a value,
/// so it stays valid after the page is released. A target that reads the page only when it needs
/// the elements must keep it until then.
///
/// ```text
/// p1, t = mkt.read_page (p0) : (mkt.page <[128, 64], bf16>, mkt.tile <[128, 64], bf16>)
/// ```
#[pliron_op(
    name = "mkt.read_page",
    format = "`(` $0 `) : (` type($0) `, ` type($1) `)`",
    operands = (page: PageType),
    results = (out_page: PageType, tile: TileType),
    interfaces = [NOpdsInterface<1>, NResultsInterface<2>],
)]
#[derive(Debug)]
pub struct ReadPageOp;

impl ReadPageOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `page` is not an [`PageType`].
    pub fn new(ctx: &mut Context, page: Value) -> Result<Self> {
        let tile_ty = {
            let page = PageType::of_value(ctx, page)?;
            TileType::get(ctx, page.shape().to_vec(), page.dtype())
        };
        let results = vec![page.get_type(ctx), tile_ty.into()];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, vec![page], vec![], 0);
        Ok(Self { op })
    }
}

impl Verify for ReadPageOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let (page, out_page) = (self.get_operand_page(ctx), self.get_result_out_page(ctx));
        verify_tile_in_page(ctx, self, page, out_page, self.get_result_tile(ctx))
    }
}

/// Writes a tile into an empty page and returns the filled page.
#[pliron_op(
    name = "mkt.write_page",
    format = "`(` $0 `, ` $1 `) : ` type($0)",
    operands = (tile: TileType, page: PageType),
    results = (out_page: PageType),
    interfaces = [NOpdsInterface<2>, OneResultInterface],
)]
#[derive(Debug)]
pub struct WritePageOp;

impl WritePageOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if `tile` does not have the shape and dtype of `page`.
    pub fn new(ctx: &mut Context, tile: Value, page: Value) -> Result<Self> {
        let results = vec![page.get_type(ctx)];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, vec![tile, page], vec![], 0);
        let write = Self { op };
        write.verify(ctx)?;
        Ok(write)
    }
}

impl Verify for WritePageOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let (page, out_page) = (self.get_operand_page(ctx), self.get_result_out_page(ctx));
        verify_tile_in_page(ctx, self, page, out_page, self.get_operand_tile(ctx))
    }
}

// =======================================================================
// WaitOp (`mkt.wait`)
// =======================================================================

/// Waits for a transfer or an MMA to finish. Operands: its token, then the values it still used.
///
/// Returns those values under new names, ready to be used or released.
///
/// ```text
/// a2, b2, acc2 = mkt.wait (tok, a1, b1, acc1) : (mkt.token , ...) -> (...)
/// ```
#[pliron_op(
    name = "mkt.wait",
    format = "`(` operands(CharSpace(`,`)) `) : ` typesig"
)]
#[derive(Debug)]
pub struct WaitOp;

impl WaitOp {
    /// Creates the op. The results have the types of `carried`.
    ///
    /// # Errors
    ///
    /// Returns an error if `token` is not a token or `carried` contains one.
    pub fn new(ctx: &mut Context, token: Value, carried: Vec<Value>) -> Result<Self> {
        let results: Vec<TypeHandle> = carried.iter().map(|v| v.get_type(ctx)).collect();
        let operands = [token].into_iter().chain(carried).collect();
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        let wait = Self { op };
        wait.verify(ctx)?;
        Ok(wait)
    }

    /// The token of the operation to wait for.
    pub fn token(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

impl Verify for WaitOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op = self.get_operation().deref(ctx);
        let token_ty: TypeHandle = TokenType::get(ctx).into();
        let mut operand_tys = op.operands().map(|v| v.get_type(ctx));
        if operand_tys.next() != Some(token_ty) {
            return verify_err!(loc, PageOpErr::WaitMissingToken);
        }
        let carried: Vec<TypeHandle> = operand_tys.collect();
        if let Some(index) = carried.iter().position(|&ty| ty == token_ty) {
            return verify_err!(loc, PageOpErr::WaitCarriesToken { index });
        }
        if !op.results().map(|v| v.get_type(ctx)).eq(carried) {
            return verify_err!(loc, PageOpErr::WaitResultMismatch);
        }
        Ok(())
    }
}
