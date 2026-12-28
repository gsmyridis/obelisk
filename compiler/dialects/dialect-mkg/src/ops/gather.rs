//! Row gather / embedding lookup (`mkg.gather`).

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::{op_interface_impl, pliron_op},
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{
    interfaces::{DimRead, GridTile, SingleDeviceInterface, StructuredOpInterface},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.gather`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GatherErr {
    #[error("mkg.gather expects a 2D table [V, D], got rank {rank}")]
    TableRank { rank: usize },
    #[error("mkg.gather expects 1D indices [B], got rank {rank}")]
    IndicesRank { rank: usize },
    #[error("mkg.gather indices must be an integer dtype, got {dtype}")]
    IndicesDType { dtype: DType },
    #[error("mkg.gather result must be {expected} with the table's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// GatherOp (`mkg.gather`)
// =======================================================================

/// Gathers rows from a 2D embedding table by integer index:
/// `res[b, d] = table[indices[b], d]`. An index outside the table is not checked.
///
/// ```text
/// x = mkg.gather (embed_tokens, token_ids)
///       : (mkg.tensor <[151936, 2048], bf16, gpu:0>, mkg.tensor <[1], si32, gpu:0>)
///         -> (mkg.tensor <[1, 2048], bf16, gpu:0>)
/// ```
#[pliron_op(
    name = "mkg.gather",
    format = "`(` $0 `, ` $1 `) ` attr_dict ` : ` typesig",
    operands = (table: TensorType, indices: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct GatherOp;

impl_no_side_effects!(GatherOp);

#[op_interface_impl]
impl StructuredOpInterface for GatherOp {
    fn grid_tiles(&self, _ctx: &Context) -> Vec<GridTile> {
        vec![GridTile::Any, GridTile::Whole]
    }

    fn operand_reads(&self, _ctx: &Context, operand: usize) -> Vec<DimRead> {
        match operand {
            0 => vec![DimRead::Whole; 2],
            _ => vec![DimRead::Axis(0)],
        }
    }
}

impl GatherOp {
    /// Creates `gather(table, indices)`. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `table` is not 2D, or `indices` is not a 1D tensor of 32- or 64-bit
    /// integers.
    pub fn new(ctx: &mut Context, table: Value, indices: Value) -> Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, table)?;
            let idx = TensorType::of_value(ctx, indices)?;
            let shape = result_shape(t.shape(), idx.shape(), idx.dtype())
                .map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
            vec![res_ty.into()],
            vec![table, indices],
            vec![],
            0,
        );
        Ok(Self { op })
    }
}

/// The shape of the result, if the operands are legal.
fn result_shape(
    table: &[Dim],
    indices: &[Dim],
    indices_dtype: DType,
) -> std::result::Result<Vec<Dim>, GatherErr> {
    if table.len() != 2 {
        return Err(GatherErr::TableRank { rank: table.len() });
    }
    if indices.len() != 1 {
        return Err(GatherErr::IndicesRank {
            rank: indices.len(),
        });
    }
    if !matches!(
        indices_dtype,
        DType::SI32 | DType::SI64 | DType::UI32 | DType::UI64
    ) {
        return Err(GatherErr::IndicesDType {
            dtype: indices_dtype,
        });
    }
    Ok(vec![indices[0].clone(), table[1].clone()])
}

impl Verify for GatherOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let table = TensorType::of_value(ctx, self.get_operand_table(ctx))?;
        let indices = TensorType::of_value(ctx, self.get_operand_indices(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let expected = result_shape(table.shape(), indices.shape(), indices.dtype())
            .map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != table.dtype() {
            return verify_err!(
                loc,
                GatherErr::ResultMismatch {
                    expected: fmt_shape(&expected),
                }
            );
        }
        Ok(())
    }
}
