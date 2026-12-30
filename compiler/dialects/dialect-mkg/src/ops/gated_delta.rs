//! The recurrence of a Gated DeltaNet (`mkg.gated_delta`).

use common::{DType, Dim, TypeExt, rows_per_sequence};
use pliron::{
    builtin::{
        attributes::FPDoubleAttr,
        op_interfaces::{NOpdsInterface, OneResultInterface},
    },
    common_traits::Verify,
    context::Context,
    derive::{op_interface_impl, pliron_op},
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    interfaces::{DimRead, GridTile, SingleDeviceInterface, StructuredOpInterface},
    types::TensorType,
};

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an `mkg.gated_delta`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GatedDeltaErr {
    #[error("mkg.gated_delta needs an epsilon that is finite and > 0")]
    Epsilon,
    #[error(
        "mkg.gated_delta updates a state [B, H, D_v, D_k] or [H, D_v, D_k] in f32 with static H, D_v, D_k"
    )]
    State,
    #[error(
        "mkg.gated_delta projections must be [B, C + (M + 1) * H], where C is the number of columns of conv, \
         [C, J], and of M updates: (M + 1) * H_k * D_k + M * H * D_v, with H_k a divisor of H"
    )]
    Projections,
    #[error("mkg.gated_delta operand `{name}` must be {expected}")]
    Operand {
        name: &'static str,
        expected: String,
    },
    #[error("mkg.gated_delta result must be [B, H * D_v] with the dtype of the projections")]
    Result,
}

// =======================================================================
// GatedDeltaOp (`mkg.gated_delta`)
// =======================================================================

/// The recurrence of a [Gated DeltaNet](https://arxiv.org/abs/2412.06464), which stands in for attention:
/// each head remembers the tokens so far in a matrix of fixed size, from keys to values. A token makes `M`
/// updates to it, each with a key and a value of its own, as in a
/// [gated DeltaProduct](https://arxiv.org/abs/2502.10297). A Gated DeltaNet has `M = 1`.
///
/// Each row of `projections` is what the layer projects a token to: a query and then `M` keys, each with
/// `H_k` heads of `D_k` elements, `M` values with `H` heads of `D_v`, `M` numbers `b` for each of the `H`
/// heads, and one number `a` for each. Consecutive value heads share a query and keys. For a token at
/// position `t`:
///
/// ```text
/// q, k[..], v[..] = silu (sum over j of conv[:, j] * rows[t - J + 1 + j])     J tokens, zeros before the first
/// q, k[m] = q / |q| / sqrt (D_k),  k[m] / |k[m]|                     |x| = sqrt (sum (x * x) + eps)
/// decay   = exp (-exp (decay_log) * log (1 + exp (a + decay_bias)))
/// S       = decay * S
/// S      += (sigmoid (b[m]) * (v[m] - S k[m])) k[m]^T                for m = 0 .. M - 1, in this order
/// result  = S q
/// ```
///
/// Operands, where `C` is `(M + 1) * H_k * D_k + M * H * D_v`:
/// - `0`: `projections`, `[B, C + (M + 1) * H]`
/// - `1`: `conv`, `[C, J]`, the filter of each column
/// - `2`: `history`, `[B, J - 1, C]`: the queries, keys and values of the last tokens
/// - `3`: `state`, `[B, H, D_v, D_k]` in `f32`
/// - `4`, `5`: `decay_log` and `decay_bias`, `[H]`
/// - `6`: `pos`, `[B]` in `si32`
///
/// `history` and `state` are updated in place. They may have fewer sequences than there are rows, or no first
/// dimension for a single one. Each sequence then has several consecutive tokens, with positions as for [`CacheAppendOp`](super::CacheAppendOp): copies of the
/// last token change nothing. At position 0 both count as zeros, whatever they hold.
///
/// Unlike with a KV cache, running a step twice is not the same as once, because `S` has no positions.
///
/// One op does all this because the state is as large as many KV cache rows, and must not travel to
/// memory between the steps.
#[pliron_op(
    name = "mkg.gated_delta",
    format = "`(` operands(CharSpace(`,`)) `) <eps = ` attr($norm_eps, $FPDoubleAttr) `> : ` typesig",
    attributes = (norm_eps: FPDoubleAttr),
    operands = (
        projections: TensorType, conv: TensorType, history: TensorType, state: TensorType,
        decay_log: TensorType, decay_bias: TensorType, pos: TensorType,
    ),
    results = (res: TensorType),
    interfaces = [NOpdsInterface<7>, OneResultInterface, SingleDeviceInterface],
)]
#[derive(Debug)]
pub struct GatedDeltaOp;

/// The sizes of a [`GatedDeltaOp`], all of which its types imply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaSizes {
    /// Value heads, each with a state.
    pub num_heads: i64,
    /// Heads of the queries and of the keys.
    pub num_key_heads: i64,
    pub key_dim: i64,
    pub value_dim: i64,
    /// Tokens that the convolution covers.
    pub kernel_size: i64,
    /// Updates of the state by one token.
    pub num_updates: i64,
}

impl GatedDeltaSizes {
    /// The columns of the query and the keys together, which are the ones that are normalized.
    pub const fn keys_dim(&self) -> i64 {
        (self.num_updates + 1) * self.num_key_heads * self.key_dim
    }

    /// The columns of the query, the keys and the values together.
    pub const fn mixed_dim(&self) -> i64 {
        self.keys_dim() + self.num_updates * self.num_heads * self.value_dim
    }
}

#[op_interface_impl]
impl StructuredOpInterface for GatedDeltaOp {
    fn grid_tiles(&self, ctx: &Context) -> Vec<GridTile> {
        let value_dim = self.sizes(ctx).map_or(1, |sizes| sizes.value_dim);
        vec![GridTile::Any, GridTile::Fixed(value_dim)]
    }

    fn operand_reads(&self, ctx: &Context, operand: usize) -> Vec<DimRead> {
        match operand {
            0 => vec![DimRead::Axis(0), DimRead::Whole],
            6 => vec![DimRead::Axis(0)],
            _ => {
                let operand = self.get_operation().deref(ctx).get_operand(operand);
                let rank = TensorType::of_value(ctx, operand).map_or(0, |t| t.rank());
                vec![DimRead::Whole; rank]
            }
        }
    }

    fn updated_operands(&self) -> Vec<usize> {
        vec![2, 3]
    }
}

impl GatedDeltaOp {
    /// Creates the op, with the operands that its documentation lists. It is not inserted into any block.
    ///
    /// # Errors
    ///
    /// Returns an error if an operand does not have the type that the documentation gives, or if `eps` is
    /// not finite and positive.
    pub fn new(ctx: &mut Context, operands: [Value; 7], eps: f64) -> Result<Self> {
        let [projections, _, _, state, ..] = operands;
        let res_ty = {
            let rows = TensorType::of_value(ctx, projections)?;
            let state = TensorType::of_value(ctx, state)?;
            // Without a legal state there is no size, and `check` says why.
            let size = match state.shape() {
                [.., Dim::Static(heads), Dim::Static(size), _] => heads * size,
                _ => 1,
            };
            let shape = rows.shape().iter().take(1).cloned();
            let shape = shape.chain([Dim::Static(size)]).collect();
            TensorType::get(ctx, shape, rows.dtype(), rows.device())
        };
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![res_ty.into()], operands.to_vec(), vec![], 0);
        let this = Self { op };
        this.set_attr_norm_eps(ctx, FPDoubleAttr::from(eps));
        this.check(ctx)?;
        Ok(this)
    }

    /// The number added to the sums of squares of queries and keys.
    ///
    /// # Panics
    ///
    /// Panics if the attribute is missing (the verifier rejects that).
    pub fn eps(&self, ctx: &Context) -> f64 {
        self.get_attr_norm_eps(ctx)
            .expect("mkg.gated_delta has an epsilon")
            .clone()
            .into()
    }

    /// The sizes that the types imply.
    ///
    /// # Errors
    ///
    /// Returns an error if they do not fit together.
    pub fn sizes(&self, ctx: &Context) -> Result<GatedDeltaSizes> {
        let loc = self.loc(ctx);
        let state = TensorType::of_value(ctx, self.get_operand_state(ctx))?;
        let conv = TensorType::of_value(ctx, self.get_operand_conv(ctx))?;
        let rows = TensorType::of_value(ctx, self.get_operand_projections(ctx))?;
        let [
            ..,
            Dim::Static(num_heads),
            Dim::Static(value_dim),
            Dim::Static(key_dim),
        ] = *state.shape()
        else {
            return verify_err!(loc, GatedDeltaErr::State);
        };
        let [_, Dim::Static(columns)] = *rows.shape() else {
            return verify_err!(loc, GatedDeltaErr::Projections);
        };
        let [Dim::Static(mixed), Dim::Static(kernel_size @ 2..)] = *conv.shape() else {
            let expected = "[C, J] with static C and J, which is at least 2".to_string();
            return verify_err!(
                loc,
                GatedDeltaErr::Operand {
                    name: "conv",
                    expected
                }
            );
        };
        // What is not convolved are the numbers: one of each update, and one more, for each head.
        let numbers = columns - mixed;
        let num_updates = numbers / num_heads - 1;
        let keys = mixed - num_updates * num_heads * value_dim;
        let num_key_heads = keys / ((num_updates + 1).max(1) * key_dim);
        let sizes = GatedDeltaSizes {
            num_heads,
            num_key_heads,
            key_dim,
            value_dim,
            kernel_size,
            num_updates,
        };
        let is_legal = numbers % num_heads == 0
            && num_updates > 0
            && num_key_heads > 0
            && num_heads % num_key_heads == 0
            && sizes.mixed_dim() == mixed;
        if !is_legal {
            return verify_err!(loc, GatedDeltaErr::Projections);
        }
        Ok(sizes)
    }

    /// Checks the epsilon and the types.
    fn check(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let has_eps = self.get_attr_norm_eps(ctx).is_some();
        if !has_eps || !self.eps(ctx).is_finite() || self.eps(ctx) <= 0.0 {
            return verify_err!(loc, GatedDeltaErr::Epsilon);
        }
        let sizes = self.sizes(ctx)?;
        let rows = TensorType::of_value(ctx, self.get_operand_projections(ctx))?;
        let (batch, dtype) = (rows.shape()[0].clone(), rows.dtype());
        if !dtype.is_float() {
            return verify_err!(loc, GatedDeltaErr::Projections);
        }
        let state = TensorType::of_value(ctx, self.get_operand_state(ctx))?;
        let sequences = match state.shape() {
            [sequences @ .., _, _, _] if rows_per_sequence(&batch, sequences).is_some() => {
                sequences.to_vec()
            }
            _ => return verify_err!(loc, GatedDeltaErr::State),
        };
        if state.dtype() != DType::F32 {
            return verify_err!(loc, GatedDeltaErr::State);
        }
        let columns = Dim::Static(sizes.mixed_dim());
        let heads = vec![Dim::Static(sizes.num_heads)];
        let kernel_size = Dim::Static(sizes.kernel_size);
        let history = [Dim::Static(sizes.kernel_size - 1), columns.clone()];
        let history = [sequences, history.to_vec()].concat();
        let expected = [
            (
                "conv",
                self.get_operand_conv(ctx),
                vec![columns, kernel_size],
                dtype,
            ),
            ("history", self.get_operand_history(ctx), history, dtype),
            (
                "decay_log",
                self.get_operand_decay_log(ctx),
                heads.clone(),
                dtype,
            ),
            ("decay_bias", self.get_operand_decay_bias(ctx), heads, dtype),
            (
                "pos",
                self.get_operand_pos(ctx),
                vec![batch.clone()],
                DType::SI32,
            ),
        ];
        for (name, value, shape, dtype) in expected {
            let ty = TensorType::of_value(ctx, value)?;
            if ty.shape() != shape || ty.dtype() != dtype {
                let expected = format!("{} {dtype}", common::fmt_shape(&shape));
                return verify_err!(loc, GatedDeltaErr::Operand { name, expected });
            }
        }
        let res = TensorType::of_value(ctx, self.get_result_res(ctx))?;
        let shape = [batch, Dim::Static(sizes.num_heads * sizes.value_dim)];
        if res.shape() != shape || res.dtype() != dtype {
            return verify_err!(loc, GatedDeltaErr::Result);
        }
        Ok(())
    }
}

impl Verify for GatedDeltaOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        self.check(ctx)
    }
}
