//! Attention together with the steps that prepare the new token (`mkg.decode_attention`).
//!
//! A front end does not build this op. [`fuse_attention`](fn@crate::passes::fuse_attention) makes it
//! from an `mkg.attention` and the ops around it, because one Task computes them all.
//!
//! No `mkf.kernel` can express it: it updates the KV cache in place, and it reads only the first
//! `pos + 1` rows of the cache, which are known at run time. Access maps can say neither.

use common::{AttentionConfig, AttentionInputErr, DType, Dim, OptionalInputs, TypeExt, fmt_shape};
use pliron::{
    builtin::op_interfaces::OneResultInterface,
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
    attributes::AttentionConfigAttr,
    interfaces::{DimRead, GridTile, SingleDeviceInterface, StructuredOpInterface},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.decode_attention`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DecodeAttentionErr {
    #[error("mkg.decode_attention is missing its attn_config attribute")]
    MissingConfig,
    #[error("invalid mkg.decode_attention config: {reason}")]
    InvalidConfig { reason: &'static str },
    #[error(
        "mkg.decode_attention expects 6 operands, 2 more with QK-norm and 1 more with sinks, got {found}"
    )]
    OperandCount { found: usize },
    #[error("mkg.decode_attention {0}")]
    InvalidInput(AttentionInputErr),
    #[error("mkg.decode_attention result must be {expected} with qkv's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// DecodeAttentionOp (`mkg.decode_attention`)
// =======================================================================

/// One decode step of grouped-query attention: each of the `B` rows is the new token of one
/// sequence. The op applies the rotary position embedding (RoPE), appends the new key and value
/// to the KV cache, and attends to all of it. With `q_norm` and `k_norm` it first applies an
/// RMSNorm to each head of the queries and keys, as Qwen3 does and Llama 3 does not. `sinks` add
/// a score to every softmax as [`OptionalInputs`] says, as in GPT-OSS, and the config may limit
/// attention to a sliding window.
///
/// Operands:
/// - `0`: `qkv`, `[B, (H_q + 2*H_kv) * D_h]` (`f16` / `bf16` / `f32`)
/// - `1`: `k_cache`, `[S_max, H_kv * D_h]` (when `B == 1`) or `[B, S_max, H_kv * D_h]`
/// - `2`: `v_cache`, same shape and dtype as `k_cache`
/// - `3`: `cos`, `[S_max, D_h / 2]` (`f32`)
/// - `4`: `sin`, `[S_max, D_h / 2]` (`f32`)
/// - `5`: `pos`, `[B]` (`si32`), 0-based cache index to write and attend up to (`0..pos+1`)
/// - `6`: `q_norm`, optional `[D_h]` (same dtype as `qkv`)
/// - `7`: `k_norm`, optional `[D_h]` (same dtype as `qkv`)
/// - `6` or `8`, the last one: `sinks`, optional `[H_q]` (same dtype as `qkv`)
///
/// `k_cache` and `v_cache` are updated in place: row `pos` is overwritten. They must be inputs of
/// the graph that nothing else uses, which [`StructuredOpInterface`] verifies.
///
/// Result:
/// - `0`: `out`, `[B, H_q * D_h]` (same dtype and device as `qkv`)
#[pliron_op(
    name = "mkg.decode_attention",
    format = "`(` operands(CharSpace(`,`)) `) ` attr_dict ` : ` typesig",
    attributes = (attn_config: AttentionConfigAttr),
    results = (res: TensorType),
    interfaces = [OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct DecodeAttentionOp;

#[op_interface_impl]
impl StructuredOpInterface for DecodeAttentionOp {
    /// `[B, H_q * D_h]`: one Task per KV head, for all the query heads that share it.
    fn grid_tiles(&self, ctx: &Context) -> Vec<GridTile> {
        let cfg = self.config(ctx);
        vec![
            GridTile::Any,
            GridTile::Fixed(cfg.group_size() * cfg.head_dim),
        ]
    }

    fn operand_reads(&self, ctx: &Context, operand: usize) -> Vec<DimRead> {
        match operand {
            0 => vec![DimRead::Axis(0), DimRead::Whole],
            5 => vec![DimRead::Axis(0)],
            _ => {
                let rank =
                    TensorType::of_value(ctx, self.operand(ctx, operand)).map_or(0, |t| t.rank());
                vec![DimRead::Whole; rank]
            }
        }
    }

    fn updated_operands(&self) -> Vec<usize> {
        vec![1, 2]
    }
}

impl DecodeAttentionOp {
    /// Creates an `mkg.decode_attention`, with the operands that the op's documentation lists. The new
    /// op is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if `config` is invalid or an operand does not have the shape and dtype
    /// that it implies.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &mut Context,
        qkv: Value,
        k_cache: Value,
        v_cache: Value,
        cos: Value,
        sin: Value,
        pos: Value,
        optional: OptionalInputs<Value>,
        config: AttentionConfig,
    ) -> Result<Self> {
        let mut operands = vec![qkv, k_cache, v_cache, cos, sin, pos];
        operands.extend(optional.iter());
        let res_ty = {
            let types = shapes_and_dtypes(ctx, &operands)?;
            let (shape, dtype) = result_type(&types, config).map_err(|e| input_error_noloc!(e))?;
            let device = TensorType::of_value(ctx, qkv)?.device();
            TensorType::get(ctx, shape, dtype, device)
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], operands, vec![], 0);
        let this = Self { op };
        this.set_attr_attn_config(ctx, AttentionConfigAttr::new(config));
        Ok(this)
    }

    /// The hyperparameters.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn config(&self, ctx: &Context) -> AttentionConfig {
        self.get_attr_attn_config(ctx)
            .expect("mkg.decode_attention has attn_config")
            .config()
    }

    /// The operands that not every model has.
    pub fn optional_inputs(&self, ctx: &Context) -> OptionalInputs<Value> {
        let op = self.get_operation().deref(ctx);
        let operands: Vec<Value> = op.operands().skip(NUM_INPUTS).collect();
        OptionalInputs::of(&operands).expect("mkg.decode_attention has a legal operand count")
    }

    /// The queries, keys and values of every row, side by side.
    pub fn qkv(&self, ctx: &Context) -> Value {
        self.operand(ctx, 0)
    }

    /// The cached keys, which the op updates.
    pub fn k_cache(&self, ctx: &Context) -> Value {
        self.operand(ctx, 1)
    }

    /// The cached values, which the op updates.
    pub fn v_cache(&self, ctx: &Context) -> Value {
        self.operand(ctx, 2)
    }

    /// The cosine table of the rotary embedding.
    pub fn cos(&self, ctx: &Context) -> Value {
        self.operand(ctx, 3)
    }

    /// The sine table of the rotary embedding.
    pub fn sin(&self, ctx: &Context) -> Value {
        self.operand(ctx, 4)
    }

    /// The position that each row writes in the caches.
    pub fn pos(&self, ctx: &Context) -> Value {
        self.operand(ctx, 5)
    }

    fn operand(&self, ctx: &Context, index: usize) -> Value {
        self.get_operation().deref(ctx).get_operand(index)
    }
}

/// How many operands are always there: `qkv`, `k_cache`, `v_cache`, `cos`, `sin` and `pos`.
const NUM_INPUTS: usize = 6;

/// The shapes and dtypes of `operands`.
///
/// # Errors
///
/// Returns an error if one of them is not a tensor.
fn shapes_and_dtypes(ctx: &Context, operands: &[Value]) -> Result<Vec<(Vec<Dim>, DType)>> {
    let describe = |&operand: &Value| {
        let ty = TensorType::of_value(ctx, operand)?;
        Ok((ty.shape().to_vec(), ty.dtype()))
    };
    operands.iter().map(describe).collect()
}

/// The shape and dtype of the result, if the operands are legal.
fn result_type(
    operands: &[(Vec<Dim>, DType)],
    config: AttentionConfig,
) -> std::result::Result<(Vec<Dim>, DType), DecodeAttentionErr> {
    config
        .validate()
        .map_err(|reason| DecodeAttentionErr::InvalidConfig { reason })?;
    let found = operands.len();
    if !(NUM_INPUTS..=NUM_INPUTS + 3).contains(&found) {
        return Err(DecodeAttentionErr::OperandCount { found });
    }
    let (batch, dtype) = config
        .check_inputs(operands)
        .map_err(DecodeAttentionErr::InvalidInput)?;
    Ok((vec![batch, Dim::Static(config.out_dim())], dtype))
}

impl Verify for DecodeAttentionOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(cfg_attr) = self.get_attr_attn_config(ctx) else {
            return verify_err!(loc, DecodeAttentionErr::MissingConfig);
        };
        let operands: Vec<Value> = self.get_operation().deref(ctx).operands().collect();
        let types = shapes_and_dtypes(ctx, &operands)?;
        let (expected_shape, expected_dtype) =
            result_type(&types, cfg_attr.config()).map_err(|e| verify_error!(loc.clone(), e))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if res.shape() != expected_shape.as_slice() || res.dtype() != expected_dtype {
            return verify_err!(
                loc,
                DecodeAttentionErr::ResultMismatch {
                    expected: fmt_shape(&expected_shape),
                }
            );
        }
        Ok(())
    }
}
