//! Root mean square normalization (`mkg.rms_norm`).

use common::{DType, Dim, TypeExt, impl_no_side_effects};
use pliron::{
    builtin::{
        attributes::FPDoubleAttr,
        op_interfaces::{NOpdsInterface, OneResultInterface},
    },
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

/// Errors from building or verifying an `mkg.rms_norm`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RmsNormErr {
    #[error("mkg.rms_norm needs an epsilon that is finite and > 0")]
    Epsilon,
    #[error("mkg.rms_norm normalizes a float tensor [.., D] with a static D")]
    Input,
    #[error("mkg.rms_norm needs a float gain for each of the D elements")]
    Gain,
    #[error("mkg.rms_norm result must have the shape of the input and a float dtype")]
    Result,
}

// =======================================================================
// RmsNormOp (`mkg.rms_norm`)
// =======================================================================

/// Divides each row by the root of its mean square, and multiplies it by a gain per column.
///
/// With `T` the dtype of the input and `R` that of the result, it computes
///
/// ```text
/// inv = rsqrt (mean (x * x) + eps)        in f32, one value per row
/// res = R (T (x * inv)) * R (gain)        rounded to T, and then the product to R
/// ```
///
/// `R` is on the op because the product may stay in `f32` for an op that rounds later.
///
/// Operands: `input: [.., D]` and `gain: [D]`.
///
/// The op does not get past `mkg`. [`fuse_attention`](fn@crate::passes::fuse_attention) takes those
/// that belong to attention, and [`expand_rms_norms`](fn@crate::passes::expand_rms_norms) writes the
/// others out.
#[pliron_op(
    name = "mkg.rms_norm",
    format = "`(` $0 `, ` $1 `) <eps = ` attr($rms_norm_eps, $FPDoubleAttr) `> : ` typesig",
    attributes = (rms_norm_eps: FPDoubleAttr),
    operands = (input: TensorType, gain: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<2>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct RmsNormOp;

impl_no_side_effects!(RmsNormOp);

impl RmsNormOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand does not have the type that the op's documentation gives, if
    /// `eps` is not finite and positive, or if `result_dtype` is not a float.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        gain: Value,
        eps: f64,
        result_dtype: DType,
    ) -> Result<Self> {
        let res_ty = {
            let x = TensorType::of_value(ctx, input)?;
            TensorType::get(ctx, x.shape().to_vec(), result_dtype, x.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], vec![input, gain], vec![], 0);
        let this = Self { op };
        this.set_attr_rms_norm_eps(ctx, FPDoubleAttr::from(eps));
        if let Some(err) = this.error(ctx)? {
            return Err(input_error_noloc!(err));
        }
        Ok(this)
    }

    /// The number added to the mean square.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn eps(&self, ctx: &Context) -> f64 {
        self.get_attr_rms_norm_eps(ctx)
            .expect("mkg.rms_norm has an epsilon")
            .clone()
            .into()
    }

    /// What is wrong with the op, if anything.
    fn error(&self, ctx: &Context) -> Result<Option<RmsNormErr>> {
        let has_eps = self.get_attr_rms_norm_eps(ctx).is_some();
        if !has_eps || !self.eps(ctx).is_finite() || self.eps(ctx) <= 0.0 {
            return Ok(Some(RmsNormErr::Epsilon));
        }
        let x = TensorType::of_value(ctx, self.get_operand_input(ctx))?;
        let gain = TensorType::of_value(ctx, self.get_operand_gain(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let [.., size @ Dim::Static(_)] = x.shape() else {
            return Ok(Some(RmsNormErr::Input));
        };
        Ok(if !x.dtype().is_float() {
            Some(RmsNormErr::Input)
        } else if gain.shape() != std::slice::from_ref(size) || !gain.dtype().is_float() {
            Some(RmsNormErr::Gain)
        } else if res.shape() != x.shape() || !res.dtype().is_float() {
            Some(RmsNormErr::Result)
        } else {
            None
        })
    }
}

impl Verify for RmsNormOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        match self.error(ctx)? {
            Some(err) => verify_err!(self.loc(ctx), err),
            None => Ok(()),
        }
    }
}
