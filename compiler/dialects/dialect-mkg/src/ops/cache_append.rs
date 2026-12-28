//! Writing one row per sequence into a KV cache (`mkg.cache_append`).

use common::{DType, Dim, TypeExt};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::Typed,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    interfaces::{SingleDeviceInterface, verify_updated_in_place},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.cache_append`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CacheAppendErr {
    #[error("mkg.cache_append writes rows [B, C] to a cache [B, positions, C] of the same dtype")]
    Row,
    #[error("mkg.cache_append needs one si32 position for each of the B rows")]
    Positions,
    #[error("mkg.cache_append result must have the type of the cache")]
    ResultMismatch,
}

// =======================================================================
// CacheAppendOp (`mkg.cache_append`)
// =======================================================================

/// The cache with `row[b]` at position `pos[b]` of sequence `b`, and all else as it was.
///
/// Operands: `cache: [B, positions, C]`, or `[positions, C]` if `B` is 1; `row: [B, C]`; and
/// `pos: [B]` in `si32`. A position outside the cache is not checked.
///
/// As a value the result is a new tensor, but the row is written in place. So the cache must be an
/// input of the graph that nothing else uses, and the op is no dead code if its result is unused:
/// the caller sees the new contents after a run.
///
/// So far only [`fuse_attention`](fn@crate::passes::fuse_attention) can compile an append.
#[pliron_op(
    name = "mkg.cache_append",
    format = "`(` $0 `, ` $1 `, ` $2 `) : ` typesig",
    operands = (cache: TensorType, row: TensorType, pos: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<3>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct CacheAppendOp;

impl CacheAppendOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand does not have the type that the op's documentation gives.
    pub fn new(ctx: &mut Context, cache: Value, row: Value, pos: Value) -> Result<Self> {
        TensorType::of_value(ctx, cache)?;
        let ty = cache.get_type(ctx);
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![ty], vec![cache, row, pos], vec![], 0);
        let this = Self { op };
        if let Some(err) = this.type_error(ctx)? {
            return Err(input_error_noloc!(err));
        }
        Ok(this)
    }

    /// What is wrong with the types, if anything.
    fn type_error(&self, ctx: &Context) -> Result<Option<CacheAppendErr>> {
        let cache = self.get_operand_cache(ctx);
        let row = TensorType::of_value(ctx, self.get_operand_row(ctx))?;
        let pos = TensorType::of_value(ctx, self.get_operand_pos(ctx))?;
        let res = self.get_result_res(ctx);
        let same_type = res.get_type(ctx) == cache.get_type(ctx);
        let cache = TensorType::of_value(ctx, cache)?;
        let [rows, cols] = row.shape() else {
            return Ok(Some(CacheAppendErr::Row));
        };
        let fits = cache_columns(cache.shape(), rows) == Some(cols) && cache.dtype() == row.dtype();
        Ok(if !fits {
            Some(CacheAppendErr::Row)
        } else if pos.shape() != std::slice::from_ref(rows) || pos.dtype() != DType::SI32 {
            Some(CacheAppendErr::Positions)
        } else if !same_type {
            Some(CacheAppendErr::ResultMismatch)
        } else {
            None
        })
    }
}

/// The columns of a KV cache for `rows` sequences: `[rows, positions, columns]`, or
/// `[positions, columns]` for one sequence. `None` if `cache` is no such shape.
pub(super) fn cache_columns<'a>(cache: &'a [Dim], rows: &Dim) -> Option<&'a Dim> {
    match cache {
        [_, cols] if *rows == Dim::ONE => Some(cols),
        [b, _, cols] if b == rows => Some(cols),
        _ => None,
    }
}

impl Verify for CacheAppendOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if let Some(err) = self.type_error(ctx)? {
            return verify_err!(self.loc(ctx), err);
        }
        verify_updated_in_place(self, 0, ctx)
    }
}
