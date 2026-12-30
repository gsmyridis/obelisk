//! Matrix multiply-accumulate on tiles: `mkt.mma` in Stage A and `mkt.mma_async` in Stage B.

use common::{DType, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    location::Location,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::types::{PageType, TileType, TokenType};

// =======================================================================
// Errors
// =======================================================================

/// Type errors of `mkt.mma` and `mkt.mma_async`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MmaErr {
    #[error(
        "MMA operands must be 2D tiles [M, K] x [K, N] + [M, N], got {lhs:?} x {rhs:?} + {acc:?}"
    )]
    ShapeMismatch {
        lhs: Vec<i64>,
        rhs: Vec<i64>,
        acc: Vec<i64>,
    },
    #[error("MMA lhs/rhs dtypes must match ({lhs} vs {rhs})")]
    DTypeMismatch { lhs: DType, rhs: DType },
    #[error("mkt.mma result type must equal accumulator type")]
    ResultMismatch,
    #[error("mkt.mma_async result types must match (lhs, rhs, accum, mkt.token)")]
    AsyncResultMismatch,
}

/// Checks the shapes and dtypes of `lhs @ rhs + accum`. The accumulator may be of any dtype.
fn verify_mma_types(
    loc: Location,
    (lhs, lhs_dtype): (&[i64], DType),
    (rhs, rhs_dtype): (&[i64], DType),
    accum: &[i64],
) -> Result<()> {
    if !lhs_dtype.multiplies(rhs_dtype) {
        return verify_err!(
            loc,
            MmaErr::DTypeMismatch {
                lhs: lhs_dtype,
                rhs: rhs_dtype,
            }
        );
    }
    match (lhs, rhs, accum) {
        ([m, k], [k2, n], [m2, n2]) if m == m2 && k == k2 && n == n2 => Ok(()),
        _ => verify_err!(
            loc,
            MmaErr::ShapeMismatch {
                lhs: lhs.to_vec(),
                rhs: rhs.to_vec(),
                acc: accum.to_vec(),
            }
        ),
    }
}

// =======================================================================
// MmaOp (`mkt.mma`)
// =======================================================================

/// `res = lhs @ rhs + accum` for tiles `[M, K]`, `[K, N]` and `[M, N]`.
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
    /// Creates the op. The result has the type of `accum`.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes do not fit.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Result<Self> {
        let results = vec![accum.get_type(ctx)];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, vec![lhs, rhs, accum], vec![], 0);
        let mma = Self { op };
        mma.verify(ctx)?;
        Ok(mma)
    }
}

impl Verify for MmaOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let accum = self.get_operand_accum(ctx);
        if self.get_result_res(ctx).get_type(ctx) != accum.get_type(ctx) {
            return verify_err!(self.loc(ctx), MmaErr::ResultMismatch);
        }
        let lhs = TileType::of_value(ctx, self.get_operand_lhs(ctx))?;
        let rhs = TileType::of_value(ctx, self.get_operand_rhs(ctx))?;
        let accum = TileType::of_value(ctx, accum)?;
        verify_mma_types(
            self.loc(ctx),
            (lhs.shape(), lhs.dtype()),
            (rhs.shape(), rhs.dtype()),
            accum.shape(),
        )
    }
}

// =======================================================================
// MmaAsyncOp (`mkt.mma_async`)
// =======================================================================

/// Starts `lhs @ rhs + accum` on two SMEM pages.
///
/// Returns both pages, which are still being read, the accumulator, which is still being written,
/// and a token. The pages are results so that only `mkt.wait` can make them ready again: a page
/// cannot be released while the GPU still reads it.
#[pliron_op(
    name = "mkt.mma_async",
    format = "`(` $0 `, ` $1 `, ` $2 `) : (` type($0) `, ` type($1) `, ` type($2) `, ` type($3) `)`",
    operands = (lhs: PageType, rhs: PageType, accum: TileType),
    results = (out_lhs: PageType, out_rhs: PageType, out_accum: TileType, token: TokenType),
    interfaces = [NOpdsInterface<3>, NResultsInterface<4>],
)]
#[derive(Debug)]
pub struct MmaAsyncOp;

impl MmaAsyncOp {
    /// Creates the op.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes or dtypes do not fit.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Result<Self> {
        let operands = vec![lhs, rhs, accum];
        let mut results: Vec<_> = operands.iter().map(|v| v.get_type(ctx)).collect();
        results.push(TokenType::get(ctx).into());
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, operands, vec![], 0);
        let mma = Self { op };
        mma.verify(ctx)?;
        Ok(mma)
    }
}

impl Verify for MmaAsyncOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let op = self.get_operation().deref(ctx);
        // The fourth result is the token.
        let mut passed_through = op.operands().zip(op.results());
        if passed_through.any(|(v, out)| v.get_type(ctx) != out.get_type(ctx)) {
            return verify_err!(self.loc(ctx), MmaErr::AsyncResultMismatch);
        }
        let lhs = PageType::of_value(ctx, self.get_operand_lhs(ctx))?;
        let rhs = PageType::of_value(ctx, self.get_operand_rhs(ctx))?;
        let accum = TileType::of_value(ctx, self.get_operand_accum(ctx))?;
        verify_mma_types(
            self.loc(ctx),
            (lhs.shape(), lhs.dtype()),
            (rhs.shape(), rhs.dtype()),
            accum.shape(),
        )
    }
}
