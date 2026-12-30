//! The largest elements of each row, as probabilities (`mkg.top_k_softmax`).

use common::{DType, Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NResultsInterface, OneOpdInterface},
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

/// Errors from building or verifying an `mkg.top_k_softmax`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TopKSoftmaxErr {
    #[error("mkg.top_k_softmax expects a 2D floating-point tensor [B, V], got {shape} {dtype}")]
    Input { shape: String, dtype: DType },
    #[error("mkg.top_k_softmax cannot select {k} elements of rows with {cols}")]
    Count { k: i64, cols: Dim },
    #[error("mkg.top_k_softmax results must be [B, k] in f32 and [B, k] in si32")]
    ResultMismatch,
}

// =======================================================================
// TopKSoftmaxOp (`mkg.top_k_softmax`)
// =======================================================================

/// Selects the `k` largest elements of each row of a 2D tensor. The results are the softmax over
/// only those, in `f32`, and their columns, in `si32`. The largest element comes first, and of
/// equal ones the first column.
///
/// ```text
/// // which experts each row goes to, and how much each of them counts
/// (p, ids) = mkg.top_k_softmax (router_logits)
///              : (mkg.tensor <[B, 32], bf16, gpu:0>)
///                -> (mkg.tensor <[B, 4], f32, gpu:0>, mkg.tensor <[B, 4], si32, gpu:0>)
/// ```
///
/// One op computes both, because the same few elements decide both.
#[pliron_op(
    name = "mkg.top_k_softmax",
    format = "`(` $0 `) : ` typesig",
    operands = (input: TensorType),
    results = (probs: TensorType, indices: TensorType),
    interfaces = [OneOpdInterface, NResultsInterface<2>, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct TopKSoftmaxOp;

impl_no_side_effects!(TopKSoftmaxOp);

#[op_interface_impl]
impl StructuredOpInterface for TopKSoftmaxOp {
    fn grid_tiles(&self, _ctx: &Context) -> Vec<GridTile> {
        vec![GridTile::Any, GridTile::Whole]
    }

    fn operand_reads(&self, _ctx: &Context, _operand: usize) -> Vec<DimRead> {
        vec![DimRead::Axis(0), DimRead::Whole]
    }
}

impl TopKSoftmaxOp {
    /// Creates the op. The new op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a 2D floating-point tensor with at least `k` columns, or
    /// if `k` is not positive.
    pub fn new(ctx: &mut Context, input: Value, k: i64) -> Result<Self> {
        let results = {
            let (shape, device) = {
                let t = TensorType::of_value(ctx, input)?;
                let shape = result_shape(t.shape(), t.dtype(), k);
                (shape.map_err(|e| input_error_noloc!(e))?, t.device())
            };
            let probs = TensorType::get(ctx, shape.clone(), DType::F32, device);
            let indices = TensorType::get(ctx, shape, DType::SI32, device);
            vec![probs.into(), indices.into()]
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, results, vec![input], vec![], 0);
        Ok(Self { op })
    }
}

/// The shape of both results, if the operand is legal.
fn result_shape(
    input: &[Dim],
    dtype: DType,
    k: i64,
) -> std::result::Result<Vec<Dim>, TopKSoftmaxErr> {
    let [rows, cols] = input else {
        let shape = fmt_shape(input);
        return Err(TopKSoftmaxErr::Input { shape, dtype });
    };
    if !dtype.is_float() {
        let shape = fmt_shape(input);
        return Err(TopKSoftmaxErr::Input { shape, dtype });
    }
    match cols {
        Dim::Static(n) if (1..=*n).contains(&k) => Ok(vec![rows.clone(), Dim::Static(k)]),
        _ => Err(TopKSoftmaxErr::Count {
            k,
            cols: cols.clone(),
        }),
    }
}

impl Verify for TopKSoftmaxOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let probs = TensorType::of_value(ctx, self.get_result_probs(ctx))?;
        let indices = TensorType::of_value(ctx, self.get_result_indices(ctx))?;
        let Some(Dim::Static(k)) = probs.shape().last() else {
            return verify_err!(loc, TopKSoftmaxErr::ResultMismatch);
        };
        let expected = result_shape(input.shape(), input.dtype(), *k)
            .map_err(|e| verify_error!(loc.clone(), e))?;
        if probs.shape() != expected
            || indices.shape() != expected
            || probs.dtype() != DType::F32
            || indices.dtype() != DType::SI32
        {
            return verify_err!(loc, TopKSoftmaxErr::ResultMismatch);
        }
        Ok(())
    }
}
