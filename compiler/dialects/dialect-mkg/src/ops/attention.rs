//! One decode step of grouped-query attention (`mkg.attention`).
//!
//! No `mkf.kernel` can express it: it updates the KV cache in place, and it reads only the first
//! `pos + 1` rows of the cache, which are known at run time. Access maps can say neither.

use common::{AttentionConfig, DType, Device, Dim, TypeExt, fmt_shape};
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

/// Errors from building or verifying an `mkg.attention`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttentionErr {
    #[error("mkg.attention is missing its attn_config attribute")]
    MissingConfig,
    #[error("invalid mkg.attention config: {reason}")]
    InvalidConfig { reason: &'static str },
    #[error(
        "mkg.attention expects 6 operands (no QK-norm) or 8 operands (with QK-norm), got {found}"
    )]
    OperandCount { found: usize },
    #[error("mkg.attention qkv must be 2D [B, {expected_cols}] float, got {got}")]
    InvalidQkv { expected_cols: i64, got: String },
    #[error("mkg.attention {name} shape/dtype mismatch: expected {expected}")]
    InvalidCache {
        name: &'static str,
        expected: String,
    },
    #[error("mkg.attention {name} must be 2D [S_max, {expected_cols}] f32")]
    InvalidRopeTable {
        name: &'static str,
        expected_cols: i64,
    },
    #[error("mkg.attention pos must be 1D [B] si32")]
    InvalidPos,
    #[error("mkg.attention {name} must be 1D [{head_dim}] with qkv's dtype")]
    InvalidQkNorm { name: &'static str, head_dim: i64 },
    #[error("mkg.attention result must be {expected} with qkv's dtype")]
    ResultMismatch { expected: String },
}

// =======================================================================
// AttentionOp (`mkg.attention`)
// =======================================================================

/// One decode step of grouped-query attention: each of the `B` rows is the new token of one
/// sequence. The op applies the rotary position embedding (RoPE), appends the new key and value
/// to the KV cache, and attends to all of it. With `q_norm` and `k_norm` it first applies an
/// RMSNorm to each head of the queries and keys, as Qwen3 does and Llama 3 does not.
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
///
/// `k_cache` and `v_cache` are updated in place: row `pos` is overwritten. They must be inputs of
/// the graph that nothing else uses, which [`StructuredOpInterface`] verifies.
///
/// Result:
/// - `0`: `out`, `[B, H_q * D_h]` (same dtype and device as `qkv`)
#[pliron_op(
    name = "mkg.attention",
    format = "`(` operands(CharSpace(`,`)) `) ` attr_dict ` : ` typesig",
    attributes = (attn_config: AttentionConfigAttr),
    results = (res: TensorType),
    interfaces = [OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct AttentionOp;

#[op_interface_impl]
impl StructuredOpInterface for AttentionOp {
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

impl AttentionOp {
    /// Creates an `mkg.attention`, with the operands that the op's documentation lists. The new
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
        qk_norm: Option<(Value, Value)>,
        config: AttentionConfig,
    ) -> Result<Self> {
        let mut operands = vec![qkv, k_cache, v_cache, cos, sin, pos];
        if let Some((qn, kn)) = qk_norm {
            operands.push(qn);
            operands.push(kn);
        }
        let res_ty = {
            let (shape, dtype, device) =
                validate_operands(ctx, &operands, config).map_err(|e| input_error_noloc!(e))?;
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
            .expect("mkg.attention has attn_config")
            .config()
    }

    /// Whether queries and keys are normalised.
    pub fn has_qk_norm(&self, ctx: &Context) -> bool {
        self.get_operation().deref(ctx).get_num_operands() == 8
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

    /// The gain of the query norm, if there is one.
    pub fn q_norm(&self, ctx: &Context) -> Option<Value> {
        self.has_qk_norm(ctx).then(|| self.operand(ctx, 6))
    }

    /// The gain of the key norm, if there is one.
    pub fn k_norm(&self, ctx: &Context) -> Option<Value> {
        self.has_qk_norm(ctx).then(|| self.operand(ctx, 7))
    }

    fn operand(&self, ctx: &Context, index: usize) -> Value {
        self.get_operation().deref(ctx).get_operand(index)
    }
}

/// Checks the operands against each other and `cfg`. Returns the shape, dtype and device of the
/// result.
fn validate_operands(
    ctx: &Context,
    operands: &[Value],
    cfg: AttentionConfig,
) -> std::result::Result<(Vec<Dim>, DType, Device), AttentionErr> {
    cfg.validate()
        .map_err(|reason| AttentionErr::InvalidConfig { reason })?;
    if !matches!(operands.len(), 6 | 8) {
        return Err(AttentionErr::OperandCount {
            found: operands.len(),
        });
    }

    let tensor = |v: Value| {
        let t = TensorType::of_value(ctx, v).map_err(|_| AttentionErr::InvalidPos)?;
        Ok((t.shape().to_vec(), t.dtype(), t.device()))
    };

    let (qkv_shape, dtype, device) = tensor(operands[0])?;
    let expected_qkv = cfg.qkv_dim();
    if qkv_shape.len() != 2 || qkv_shape[1] != Dim::Static(expected_qkv) || !dtype.is_float() {
        return Err(AttentionErr::InvalidQkv {
            expected_cols: expected_qkv,
            got: format!("{} {}", fmt_shape(&qkv_shape), dtype),
        });
    }
    let batch = qkv_shape[0].clone();

    let (kc_shape, kc_dtype, _) = tensor(operands[1])?;
    let (vc_shape, vc_dtype, _) = tensor(operands[2])?;
    let expected_kv = Dim::Static(cfg.kv_dim());
    let s_max = match kc_shape.as_slice() {
        [s, kv] if batch == Dim::ONE && *kv == expected_kv => s.clone(),
        [b, s, kv] if *b == batch && *kv == expected_kv => s.clone(),
        _ => {
            return Err(AttentionErr::InvalidCache {
                name: "k_cache",
                expected: if batch == Dim::ONE {
                    format!("[S_max, {}] or [1, S_max, {}]", cfg.kv_dim(), cfg.kv_dim())
                } else {
                    format!("[{batch}, S_max, {}]", cfg.kv_dim())
                },
            });
        }
    };
    if kc_dtype != dtype {
        return Err(AttentionErr::InvalidCache {
            name: "k_cache",
            expected: format!("{dtype}"),
        });
    }
    if vc_shape != kc_shape || vc_dtype != dtype {
        return Err(AttentionErr::InvalidCache {
            name: "v_cache",
            expected: format!("{} {dtype}", fmt_shape(&kc_shape)),
        });
    }

    let half_d = cfg.head_dim / 2;
    for (name, val) in [("cos", operands[3]), ("sin", operands[4])] {
        let (sh, dt, _) = tensor(val)?;
        if sh.as_slice() != [s_max.clone(), Dim::Static(half_d)] || dt != DType::F32 {
            return Err(AttentionErr::InvalidRopeTable {
                name,
                expected_cols: half_d,
            });
        }
    }

    let (pos_shape, pos_dtype, _) = tensor(operands[5])?;
    if pos_shape.as_slice() != [batch.clone()] || pos_dtype != DType::SI32 {
        return Err(AttentionErr::InvalidPos);
    }

    if operands.len() == 8 {
        for (name, val) in [("q_norm", operands[6]), ("k_norm", operands[7])] {
            let (sh, dt, _) = tensor(val)?;
            if sh.as_slice() != [Dim::Static(cfg.head_dim)] || dt != dtype {
                return Err(AttentionErr::InvalidQkNorm {
                    name,
                    head_dim: cfg.head_dim,
                });
            }
        }
    }

    Ok((vec![batch, Dim::Static(cfg.out_dim())], dtype, device))
}

impl Verify for AttentionOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(cfg_attr) = self.get_attr_attn_config(ctx) else {
            return verify_err!(loc, AttentionErr::MissingConfig);
        };
        let operands: Vec<Value> = self.get_operation().deref(ctx).operands().collect();
        let (expected_shape, expected_dtype, _) =
            validate_operands(ctx, &operands, cfg_attr.config())
                .map_err(|e| verify_error!(loc.clone(), e))?;
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        if res.shape() != expected_shape.as_slice() || res.dtype() != expected_dtype {
            return verify_err!(
                loc,
                AttentionErr::ResultMismatch {
                    expected: fmt_shape(&expected_shape),
                }
            );
        }
        Ok(())
    }
}
