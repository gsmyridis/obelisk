//! A range of one dimension (`mkg.slice`).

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

use crate::{attributes::SliceAttr, interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.slice`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SliceErr {
    #[error("mkg.slice is missing its range")]
    MissingRange,
    #[error("mkg.slice has no dimension {dim} in an operand of rank {rank}")]
    InvalidDim { dim: usize, rank: usize },
    #[error("mkg.slice of {size} elements from {start} does not fit a dimension of size {dim}")]
    OutOfRange { start: i64, size: i64, dim: Dim },
    #[error("mkg.slice result must be {expected} with the operand's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// SliceOp (`mkg.slice`)
// =======================================================================

/// Takes `size` consecutive elements along one dimension, which must have a static size.
///
/// ```text
/// k = mkg.slice (qkv) <dim = 1, start = 2048, size = 1024>
///       : (mkg.tensor <[B, 4096], bf16, gpu:0>) -> (mkg.tensor <[B, 1024], bf16, gpu:0>)
/// ```
///
/// So far only [`fuse_attention`](fn@crate::passes::fuse_attention) can compile a slice.
#[pliron_op(
    name = "mkg.slice",
    format = "`(` $0 `) ` attr($slice_range, $SliceAttr) ` : ` typesig",
    attributes = (slice_range: SliceAttr),
    operands = (input: TensorType),
    results = (res: TensorType),
    interfaces = [OneOpdInterface, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct SliceOp;

impl_no_side_effects!(SliceOp);

impl SliceOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` is not a tensor or does not have the elements of `range`.
    pub fn new(ctx: &mut Context, input: Value, range: SliceAttr) -> Result<Self> {
        let res_ty = {
            let t = TensorType::of_value(ctx, input)?;
            let shape = sliced_shape(t.shape(), range).map_err(|e| input_error_noloc!(e))?;
            TensorType::get(ctx, shape, t.dtype(), t.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input], vec![], 0);
        let this = Self { op };
        this.set_attr_slice_range(ctx, range);
        Ok(this)
    }

    /// The elements that the op takes.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn range(&self, ctx: &Context) -> SliceAttr {
        *self
            .get_attr_slice_range(ctx)
            .expect("mkg.slice has a range")
    }
}

fn sliced_shape(shape: &[Dim], range: SliceAttr) -> std::result::Result<Vec<Dim>, SliceErr> {
    let SliceAttr { dim, start, size } = range;
    let rank = shape.len();
    let full = shape.get(dim).ok_or(SliceErr::InvalidDim { dim, rank })?;
    let fits = match full {
        Dim::Static(n) => {
            start >= 0 && size > 0 && start.checked_add(size).is_some_and(|e| e <= *n)
        }
        Dim::Symbolic(_) => false,
    };
    if !fits {
        let dim = full.clone();
        return Err(SliceErr::OutOfRange { start, size, dim });
    }
    let mut sliced = shape.to_vec();
    sliced[dim] = Dim::Static(size);
    Ok(sliced)
}

impl Verify for SliceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let input = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let Some(range) = self.get_attr_slice_range(ctx) else {
            return verify_err!(loc, SliceErr::MissingRange);
        };
        let expected =
            sliced_shape(input.shape(), *range).map_err(|e| verify_error!(loc.clone(), e))?;
        if res.shape() != expected.as_slice() || res.dtype() != input.dtype() {
            let expected = fmt_shape(&expected);
            return verify_err!(loc, SliceErr::ResultMismatch { expected });
        }
        Ok(())
    }
}
