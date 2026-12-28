//! Explicit broadcasting (`mkg.broadcast`).

use common::{Dim, TypeExt, fmt_shape, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{OneOpdInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err, verify_error,
};
use thiserror::Error;

use crate::{attributes::DimsAttr, interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.broadcast`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BroadcastErr {
    #[error("mkg.broadcast is missing `dims`")]
    MissingDims,
    #[error("mkg.broadcast has {found} dims for an operand of rank {rank}")]
    DimCount { found: usize, rank: usize },
    #[error("mkg.broadcast dim {dim} is out of range or repeated")]
    InvalidDim { dim: usize },
    #[error("mkg.broadcast maps operand shape {from} to {to} along dims {dims:?}: sizes differ")]
    SizeMismatch {
        from: String,
        to: String,
        dims: Vec<usize>,
    },
    #[error("mkg.broadcast must keep the dtype")]
    DTypeChanged,
}

// =======================================================================
// BroadcastOp (`mkg.broadcast`)
// =======================================================================

/// Copies a tensor along the dimensions of `shape` that it does not have.
///
/// Operand dimension `i` becomes result dimension `dims[i]`. Result dimensions
/// not listed in `dims` are new, and the operand is repeated along them:
///
/// ```text
/// // one gain per column:  res[b, k] = gamma[k]
/// v1 = mkg.broadcast (gamma) dims [1]
///        : (mkg.tensor <[2048], bf16, gpu:0>) -> (mkg.tensor <[B, 2048], bf16, gpu:0>)
/// ```
///
/// An operand dimension of literal size 1 may also be repeated in place. A
/// symbol is never assumed to be 1.
///
/// No copy is ever materialised: lowering folds the op into the access map of
/// the kernel that reads it.
#[pliron_op(
    name = "mkg.broadcast",
    format = "`(` $0 `) dims ` attr($broadcast_dims, $DimsAttr) ` : ` typesig",
    attributes = (broadcast_dims: DimsAttr),
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct BroadcastOp;

impl_no_side_effects!(BroadcastOp);

impl BroadcastOp {
    /// Creates a broadcast of `input` to `shape`. The new op is not inserted
    /// into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor or `dims` does not map its
    /// shape into `shape`.
    pub fn new(ctx: &mut Context, input: Value, shape: Vec<Dim>, dims: Vec<usize>) -> Result<Self> {
        let dims = DimsAttr::new(dims);
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            check(t.shape(), &shape, &dims).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_broadcast_dims(ctx, dims);
        Ok(this)
    }

    /// The result dimension each operand dimension maps to.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_broadcast_dims(ctx)
            .expect("mkg.broadcast has dims")
            .dims()
            .to_vec()
    }

    /// The result dimensions along which the value is constant: those that
    /// are new, and those stretched from size 1.
    pub fn repeated_dims(&self, ctx: &Context) -> Result<Vec<usize>> {
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let dims = self.dims(ctx);
        Ok((0..res.rank())
            .filter(|r| match dims.iter().position(|d| d == r) {
                Some(i) => input.shape()[i] == Dim::ONE,
                None => true,
            })
            .collect())
    }
}

/// Whether a tensor of shape `from` can be broadcast to `to` along `dims`.
fn check(from: &[Dim], to: &[Dim], dims: &DimsAttr) -> std::result::Result<(), BroadcastErr> {
    if dims.dims().len() != from.len() {
        return Err(BroadcastErr::DimCount {
            found: dims.dims().len(),
            rank: from.len(),
        });
    }
    if let Some(dim) = dims.first_invalid(to.len()) {
        return Err(BroadcastErr::InvalidDim { dim });
    }
    if from
        .iter()
        .zip(dims.dims())
        .any(|(f, &d)| *f != Dim::ONE && *f != to[d])
    {
        return Err(BroadcastErr::SizeMismatch {
            from: fmt_shape(from),
            to: fmt_shape(to),
            dims: dims.dims().to_vec(),
        });
    }
    Ok(())
}

impl Verify for BroadcastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let Some(dims) = self.get_attr_broadcast_dims(ctx) else {
            return verify_err!(loc, BroadcastErr::MissingDims);
        };
        if input.dtype() != res.dtype() {
            return verify_err!(loc, BroadcastErr::DTypeChanged);
        }
        check(input.shape(), res.shape(), &dims).map_err(|e| verify_error!(loc, e))
    }
}
