//! Rotary position embedding (`mkg.rope`).

use common::{DType, Dim, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    common_traits::Verify,
    context::Context,
    derive::pliron_op,
    input_error_noloc,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.rope`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RopeErr {
    #[error("mkg.rope rotates a float tensor [B, .., D] with an even, static D")]
    Input,
    #[error("mkg.rope tables must both be [positions, D / 2] f32")]
    Tables,
    #[error("mkg.rope needs one si32 position for each of the B rows")]
    Positions,
    #[error("mkg.rope result must have the shape of the input and a float dtype")]
    Result,
}

// =======================================================================
// RopeOp (`mkg.rope`)
// =======================================================================

/// Rotates pairs of elements by an angle that grows with the position of their row (RoPE).
///
/// Elements `i` and `i + D/2` of the last dimension are a pair. With `c = cos[pos[b], i]` and
/// `s = sin[pos[b], i]`, row `b` of the result has
///
/// ```text
/// res[b, .., i]       = x[b, .., i] * c - x[b, .., i + D/2] * s
/// res[b, .., i + D/2] = x[b, .., i + D/2] * c + x[b, .., i] * s
/// ```
///
/// This is computed in `f32` and rounded once, to the dtype of the result. The dtype is on the op
/// for the reason it is on `mkg.matmul`: `x` may be wider than what is stored.
///
/// Operands: `x: [B, .., D]`, `cos` and `sin: [positions, D / 2]` in `f32`, and `pos: [B]` in
/// `si32`. A position outside the tables is not checked.
///
/// So far only [`fuse_attention`](fn@crate::passes::fuse_attention) can compile a rotation.
#[pliron_op(
    name = "mkg.rope",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) : ` typesig",
    operands = (input: TensorType, cos: TensorType, sin: TensorType, pos: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<4>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct RopeOp;

impl_no_side_effects!(RopeOp);

impl RopeOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand does not have the type that the op's documentation gives, or
    /// if `result_dtype` is not a float.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        cos: Value,
        sin: Value,
        pos: Value,
        result_dtype: DType,
    ) -> Result<Self> {
        let res_ty = {
            let x = TensorType::of_value(ctx, input)?;
            TensorType::get(ctx, x.shape().to_vec(), result_dtype, x.device())
        };
        let operands = vec![input, cos, sin, pos];
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], operands, vec![], 0);
        let this = Self { op };
        if let Some(err) = this.type_error(ctx)? {
            return Err(input_error_noloc!(err));
        }
        Ok(this)
    }

    /// What is wrong with the types, if anything.
    fn type_error(&self, ctx: &Context) -> Result<Option<RopeErr>> {
        let x = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let cos = TensorType::of_value(ctx, self.get_operand_cos(ctx))?;
        let sin = TensorType::of_value(ctx, self.get_operand_sin(ctx))?;
        let pos = TensorType::of_value(ctx, self.get_operand_pos(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let [rows, .., Dim::Static(d)] = x.shape() else {
            return Ok(Some(RopeErr::Input));
        };
        let is_table = |t: &TensorType| {
            t.dtype() == DType::F32 && matches!(t.shape(), [_, Dim::Static(half)] if half * 2 == *d)
        };
        Ok(if !x.dtype().is_float() || d % 2 != 0 {
            Some(RopeErr::Input)
        } else if !is_table(&cos) || cos.shape() != sin.shape() || cos.dtype() != sin.dtype() {
            Some(RopeErr::Tables)
        } else if pos.shape() != std::slice::from_ref(rows) || pos.dtype() != DType::SI32 {
            Some(RopeErr::Positions)
        } else if res.shape() != x.shape() || !res.dtype().is_float() {
            Some(RopeErr::Result)
        } else {
            None
        })
    }
}

impl Verify for RopeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        match self.type_error(ctx)? {
            Some(err) => verify_err!(self.loc(ctx), err),
            None => Ok(()),
        }
    }
}
