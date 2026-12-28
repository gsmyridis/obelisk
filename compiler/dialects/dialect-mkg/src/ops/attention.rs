//! Attention of one query per head to a KV cache (`mkg.attention`).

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

use super::cache_append::cache_columns;
use crate::{interfaces::SingleDeviceInterface, types::TensorType};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.attention`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttentionErr {
    #[error("mkg.attention needs a scale that is finite and > 0")]
    Scale,
    #[error("mkg.attention queries must be a float tensor [B, heads, head_dim] of static heads")]
    Queries,
    #[error(
        "mkg.attention caches must both be [B, positions, kv_heads * head_dim] with the queries' \
         dtype, where kv_heads divides heads"
    )]
    Caches,
    #[error("mkg.attention needs one si32 position for each of the B rows")]
    Positions,
    #[error("mkg.attention result must be [B, heads * head_dim] with the queries' dtype")]
    ResultMismatch,
}

// =======================================================================
// AttentionOp (`mkg.attention`)
// =======================================================================

/// Attention of the new token of each sequence to the tokens in its cache.
///
/// For query head `h` of sequence `b`, with the keys `K` and values `V` of its KV head:
///
/// ```text
/// weights        = softmax over t in 0..=pos[b] of (q[b, h] . K[t]) * scale
/// res[b, h, ..]  = sum over t of weights[t] * V[t]
/// ```
///
/// `heads / kv_heads` consecutive query heads share a KV head (grouped-query attention). The number
/// of KV heads follows from the width of the caches.
///
/// This is one op and not a product, a softmax and a product, because its kernel never holds the
/// weights: it streams the cache once and keeps a running softmax. What happens to queries, keys
/// and values before is up to other ops, such as `mkg.rope` and `mkg.cache_append`.
/// [`fuse_attention`](fn@crate::passes::fuse_attention) brings them back into one Task.
///
/// Operands: `q: [B, heads, head_dim]`; `k` and `v: [B, positions, kv_heads * head_dim]`, without
/// the first dimension if `B` is 1; and `pos: [B]` in `si32`. The heads of the result are side by
/// side, as in the caches.
#[pliron_op(
    name = "mkg.attention",
    format = "`(` $0 `, ` $1 `, ` $2 `, ` $3 `) <scale = ` attr($attention_scale, $FPDoubleAttr) `> : ` typesig",
    attributes = (attention_scale: FPDoubleAttr),
    operands = (q: TensorType, k: TensorType, v: TensorType, pos: TensorType),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<4>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct AttentionOp;

impl_no_side_effects!(AttentionOp);

impl AttentionOp {
    /// Creates the op. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand does not have the type that the op's documentation gives, or
    /// if `scale` is not a positive number.
    pub fn new(
        ctx: &mut Context,
        q: Value,
        k: Value,
        v: Value,
        pos: Value,
        scale: f64,
    ) -> Result<Self> {
        let res_ty = {
            let ty = TensorType::of_value(ctx, q)?;
            let shape = result_shape(ty.shape())
                .ok_or_else(|| input_error_noloc!(AttentionErr::Queries))?;
            TensorType::get(ctx, shape, ty.dtype(), ty.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(
            ctx,
            info,
            vec![res_ty.into()],
            vec![q, k, v, pos],
            vec![],
            0,
        );
        let this = Self { op };
        this.set_attr_attention_scale(ctx, FPDoubleAttr::from(scale));
        if let Some(err) = this.error(ctx)? {
            return Err(input_error_noloc!(err));
        }
        Ok(this)
    }

    /// What the scores are multiplied by before the softmax.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn scale(&self, ctx: &Context) -> f64 {
        self.get_attr_attention_scale(ctx)
            .expect("mkg.attention has a scale")
            .clone()
            .into()
    }

    /// What is wrong with the scale or the types, if anything.
    fn error(&self, ctx: &Context) -> Result<Option<AttentionErr>> {
        let scale = self.get_attr_attention_scale(ctx);
        let scale = scale.map(|scale| f64::from(scale.clone()));
        if !scale.is_some_and(|scale| scale.is_finite() && scale > 0.0) {
            return Ok(Some(AttentionErr::Scale));
        }
        let q = TensorType::of_value(ctx, self.get_operand_q(ctx))?;
        let k = TensorType::of_value(ctx, self.get_operand_k(ctx))?;
        let v = TensorType::of_value(ctx, self.get_operand_v(ctx))?;
        let pos = TensorType::of_value(ctx, self.get_operand_pos(ctx))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let Some(expected) = result_shape(q.shape()) else {
            return Ok(Some(AttentionErr::Queries));
        };
        let rows = &expected[0];
        // `heads * head_dim` is a multiple of `kv_heads * head_dim` exactly if the heads divide.
        let caches_fit = match (cache_columns(k.shape(), rows), &expected[1], &q.shape()[2]) {
            (Some(Dim::Static(kv)), Dim::Static(all), Dim::Static(head)) => {
                *kv > 0 && kv % head == 0 && all % kv == 0
            }
            _ => false,
        };
        Ok(if !q.dtype().is_float() {
            Some(AttentionErr::Queries)
        } else if !caches_fit
            || (k.shape(), k.dtype()) != (v.shape(), v.dtype())
            || k.dtype() != q.dtype()
        {
            Some(AttentionErr::Caches)
        } else if pos.shape() != std::slice::from_ref(rows) || pos.dtype() != DType::SI32 {
            Some(AttentionErr::Positions)
        } else if res.shape() != expected || res.dtype() != q.dtype() {
            Some(AttentionErr::ResultMismatch)
        } else {
            None
        })
    }
}

/// `[B, heads * head_dim]`, or `None` if `q` is not `[B, heads, head_dim]` with static heads.
fn result_shape(q: &[Dim]) -> Option<Vec<Dim>> {
    match q {
        [rows, Dim::Static(heads), Dim::Static(head_dim)] if *heads > 0 && *head_dim > 0 => {
            let cols = heads.checked_mul(*head_dim)?;
            Some(vec![rows.clone(), Dim::Static(cols)])
        }
        _ => None,
    }
}

impl Verify for AttentionOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        match self.error(ctx)? {
            Some(err) => verify_err!(self.loc(ctx), err),
            None => Ok(()),
        }
    }
}
