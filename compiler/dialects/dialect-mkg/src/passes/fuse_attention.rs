//! Fuses attention with the steps that prepare the new token.
//!
//! ```text
//! q  = rope (norm (heads of qkv), pos)
//! k  = rope (norm (heads of qkv), pos)
//! k' = cache_append (k_cache, k, pos)            ->    y = decode_attention (qkv, k_cache, v_cache, ..)
//! v' = cache_append (v_cache, heads of qkv, pos)
//! y  = attention (q, k', v', pos)
//! ```
//!
//! These steps touch one token, and attention touches all of them. So they are cheap inside its
//! Task, where the new query, key and value stay in registers. On their own they would cost a Task
//! and an Event wait in every layer. Where several Tasks share one long cache, each prepares the
//! query again instead of waiting for a Task that does it once, and one of them appends.
//!
//! The pass changes no result: `mkg.decode_attention` rounds where the separate ops do. If the
//! steps are not those that its kernel has, compilation fails with the reason. Neither attention
//! nor its steps have a kernel of their own, so a slower program is never the silent outcome.
//!
//! It runs before every other pass. [`split_init`](fn@super::split_init) would otherwise store the
//! gains of the norms in `f32`, where the kernel wants them as the checkpoint has them.

use common::{AttentionConfig, Combiner, DType, Dim, OptionalInputs, TypeExt};
use pliron::{
    context::{Context, Ptr},
    input_error,
    irbuild::IRStatus,
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};
use thiserror::Error;

use super::{cleanup, insert_like};
use crate::{
    attributes::SliceAttr,
    ops::{
        AddOp, AttentionOp, BroadcastOp, CacheAppendOp, CastOp, ConstOp, DecodeAttentionOp,
        GraphOp, MulOp, ReduceOp, ReshapeOp, RopeOp, RsqrtOp, SliceOp,
    },
    types::TensorType,
};

/// An attention whose steps are not those that its kernel has.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("mkg.attention has no kernel for the steps before it: {reason}")]
pub struct FuseAttentionErr {
    pub reason: &'static str,
}

// =======================================================================
// The pass
// =======================================================================

/// Replaces every `mkg.attention` of `graph` and the steps before it by an `mkg.decode_attention`.
///
/// # Errors
///
/// Returns a [`FuseAttentionErr`] for an attention whose steps are others than those in the
/// [module docs](self), where the norms are optional.
pub fn fuse_attention(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    let ops: Vec<_> = graph.get_entry_block(ctx).iter(ctx).collect();
    let mut changed = IRStatus::Unchanged;
    for op in ops {
        let Some(attention) = Operation::get_op::<AttentionOp>(op, ctx) else {
            continue;
        };
        let steps = match_steps(ctx, attention)
            .map_err(|reason| input_error!(attention.loc(ctx), FuseAttentionErr { reason }))?;
        replace(ctx, attention, steps)?;
        changed = IRStatus::Changed;
    }
    if changed == IRStatus::Changed {
        cleanup(ctx, graph)?;
    }
    Ok(changed)
}

fn replace(ctx: &mut Context, attention: AttentionOp, steps: Steps) -> Result<()> {
    let old = attention.get_operation();
    let [k_cache, v_cache] = steps.appends.map(|append| append.get_operand_cache(ctx));
    let Rotation { cos, sin, pos } = steps.rotation;
    let new = DecodeAttentionOp::new(
        ctx,
        steps.qkv,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        steps.optional,
        steps.config,
    )?;
    insert_like(ctx, new.get_operation(), old, old);
    let result = new.get_operation().deref(ctx).get_result(0);
    attention
        .get_result_res(ctx)
        .replace_all_uses_with(ctx, &result);
    Operation::erase(old, ctx);
    // Dead-code elimination keeps an append, because it writes. The new op does so now.
    for append in steps.appends {
        Operation::erase(append.get_operation(), ctx);
    }
    Ok(())
}

// =======================================================================
// Matching the steps
// =======================================================================

type Match<T> = std::result::Result<T, &'static str>;

/// What `mkg.decode_attention` needs to know.
struct Steps {
    qkv: Value,
    /// Of the keys and of the values.
    appends: [CacheAppendOp; 2],
    rotation: Rotation,
    optional: OptionalInputs<Value>,
    config: AttentionConfig,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Rotation {
    cos: Value,
    sin: Value,
    pos: Value,
}

/// Matches what the types do not already imply. For example, the verifiers of the ops compare every
/// dtype and batch size with those of the caches.
fn match_steps(ctx: &Context, attention: AttentionOp) -> Match<Steps> {
    let q = match_heads(ctx, attention.q(ctx))?;
    let k_append = match_append(ctx, attention.k(ctx))?;
    let v_append = match_append(ctx, attention.v(ctx))?;
    let k_flat = producer::<ReshapeOp>(ctx, k_append.get_operand_row(ctx))
        .ok_or("the new key must be rotated heads, side by side")?;
    let k = match_heads(ctx, k_flat.get_operand_input(ctx))?;
    let (qkv, v) = match_slice(ctx, v_append.get_operand_row(ctx))?;

    if q.rotation != k.rotation {
        return Err("queries and keys must be rotated by the same angles");
    }
    let pos = q.rotation.pos;
    let positions = [
        attention.pos(ctx),
        k_append.get_operand_pos(ctx),
        v_append.get_operand_pos(ctx),
    ];
    if positions.iter().any(|&other| other != pos) {
        return Err("rotation, caches and attention must use the same positions");
    }
    let side_by_side = q.columns.start == 0
        && k.columns.start == q.columns.size
        && v.start == k.columns.start + k.columns.size
        && [q.columns.dim, k.columns.dim, v.dim] == [1; 3];
    if [q.projection, k.projection] != [qkv; 2] || !side_by_side {
        return Err("queries, keys and values must be the columns of one tensor, in this order");
    }
    let (qk_norm, eps) = match (q.norm, k.norm) {
        (None, None) => (None, UNUSED_EPS),
        (Some(q), Some(k)) if q.eps == k.eps => (Some((q.gain, k.gain)), q.eps),
        _ => return Err("queries and keys must be normalized alike"),
    };
    let config = AttentionConfig::new(
        q.columns.size / q.head_dim,
        k.columns.size / k.head_dim,
        q.head_dim,
        attention.scale(ctx),
        eps,
    )
    .with_sliding_window(attention.sliding_window(ctx));
    Ok(Steps {
        qkv,
        appends: [k_append, v_append],
        rotation: q.rotation,
        optional: OptionalInputs {
            qk_norm,
            sinks: attention.sinks(ctx),
        },
        config,
    })
}

/// The epsilon in the config of an attention without norms, which nothing reads. It has to be
/// positive to be valid.
const UNUSED_EPS: f64 = 1e-6;

/// The queries or the keys of the new tokens.
struct Heads {
    /// The tensor that they are columns of.
    projection: Value,
    columns: SliceAttr,
    head_dim: i64,
    norm: Option<RmsNorm>,
    rotation: Rotation,
}

fn match_heads(ctx: &Context, value: Value) -> Match<Heads> {
    let rope = producer::<RopeOp>(ctx, value).ok_or("queries and keys must be rotated")?;
    let rotated = rope.get_operand_input(ctx);
    let norm = match_rms_norm(ctx, rotated);
    let heads = norm.map_or(rotated, |norm| norm.input);
    let split = producer::<ReshapeOp>(ctx, heads).ok_or(
        "only an RMSNorm that is not rounded again (out_dtype f32) can come before the rotation",
    )?;
    let (projection, columns) = match_slice(ctx, split.get_operand_input(ctx))?;
    let Some(&[_, _, Dim::Static(head_dim)]) = shape(ctx, heads).as_deref() else {
        return Err("queries and keys must be [batch, heads, head_dim]");
    };
    Ok(Heads {
        projection,
        columns,
        head_dim,
        norm,
        rotation: Rotation {
            cos: rope.get_operand_cos(ctx),
            sin: rope.get_operand_sin(ctx),
            pos: rope.get_operand_pos(ctx),
        },
    })
}

fn match_slice(ctx: &Context, value: Value) -> Match<(Value, SliceAttr)> {
    let slice = producer::<SliceOp>(ctx, value)
        .ok_or("queries, keys and values must be slices of one projection")?;
    Ok((slice.get_operand_input(ctx), slice.range(ctx)))
}

fn match_append(ctx: &Context, cache: Value) -> Match<CacheAppendOp> {
    let append = producer::<CacheAppendOp>(ctx, cache)
        .ok_or("both caches must be results of mkg.cache_append")?;
    // Another reader would have to wait until the new op has written the row.
    if cache.num_uses(ctx) != 1 {
        return Err("nothing else may use a cache after the append");
    }
    Ok(append)
}

// =======================================================================
// Matching an RMSNorm
// =======================================================================

/// An RMSNorm along the last dimension.
#[derive(Clone, Copy)]
struct RmsNorm {
    input: Value,
    gain: Value,
    eps: f64,
}

/// Matches the RMSNorm whose result is `value`, in the form in which the front end writes it out:
///
/// ```text
/// wide   = cast (input) to f32
/// inv    = rsqrt (reduce <add> (wide * wide) * (1 / D) + eps)
/// value  = cast (cast (wide * inv) to T) to f32 * cast (gain) to f32        T is the input's dtype
/// ```
///
/// A cast between equal dtypes is left out. The order of the roundings is part of the form, because
/// the kernel has the same. A norm whose product with the gain is rounded to `T` is another one.
fn match_rms_norm(ctx: &Context, value: Value) -> Option<RmsNorm> {
    let last = shape(ctx, value)?.len().checked_sub(1)?;
    let (rounded, gain) = match_scaling(ctx, value, &[last])?;
    let gain = widened(ctx, gain)?;
    let narrow = widened(ctx, rounded)?;
    let scaled = widen_source(ctx, narrow);

    let per_row: Vec<usize> = (0..last).collect();
    let (wide, inv_rms) = match_scaling(ctx, scaled, &per_row)?;
    let input = widened(ctx, wide)?;
    let same_dtype = [narrow, gain].map(|v| dtype(ctx, v)) == [dtype(ctx, input); 2];

    let variance = producer::<RsqrtOp>(ctx, inv_rms)?.get_operand_input(ctx);
    let add = producer::<AddOp>(ctx, variance)?;
    let eps = match_constant(ctx, add.get_operand_rhs(ctx))?;
    let mean = producer::<MulOp>(ctx, add.get_operand_lhs(ctx))?;
    let weight = match_constant(ctx, mean.get_operand_rhs(ctx))?;
    let sum = producer::<ReduceOp>(ctx, mean.get_operand_lhs(ctx))?;
    let square = producer::<MulOp>(ctx, sum.get_operand_input(ctx))?;

    let Dim::Static(size) = shape(ctx, value)?[last] else {
        return None;
    };
    let is_mean_square = weight == 1.0 / size as f64
        && sum.combiner(ctx) == Combiner::Add
        && sum.dims(ctx) == [last]
        && [square.get_operand_lhs(ctx), square.get_operand_rhs(ctx)] == [wide; 2];
    (same_dtype && is_mean_square).then_some(RmsNorm { input, gain, eps })
}

/// Matches `x * broadcast (scale) dims` and returns `(x, scale)`.
fn match_scaling(ctx: &Context, value: Value, dims: &[usize]) -> Option<(Value, Value)> {
    let mul = producer::<MulOp>(ctx, value)?;
    let scale = producer::<BroadcastOp>(ctx, mul.get_operand_rhs(ctx))?;
    (scale.dims(ctx) == dims).then(|| (mul.get_operand_lhs(ctx), scale.get_operand_input(ctx)))
}

/// Matches a constant that is repeated to some shape.
fn match_constant(ctx: &Context, value: Value) -> Option<f64> {
    let repeated = producer::<BroadcastOp>(ctx, value)?.get_operand_input(ctx);
    Some(producer::<ConstOp>(ctx, repeated)?.value(ctx))
}

/// What `value`, which must be `f32`, was cast from, or `value` itself if it is no cast.
fn widened(ctx: &Context, value: Value) -> Option<Value> {
    (dtype(ctx, value)? == DType::F32).then(|| widen_source(ctx, value))
}

/// The operand of the cast that made `value`, or `value` itself if it is no cast.
fn widen_source(ctx: &Context, value: Value) -> Value {
    producer::<CastOp>(ctx, value).map_or(value, |cast| cast.get_operand_input(ctx))
}

// =======================================================================
// Helpers
// =======================================================================

/// The op that defines `value`, if it is a `T`.
fn producer<T: Op>(ctx: &Context, value: Value) -> Option<T> {
    let op: Ptr<Operation> = value.defining_op()?;
    Operation::get_op::<T>(op, ctx)
}

fn shape(ctx: &Context, value: Value) -> Option<Vec<Dim>> {
    Some(TensorType::of_value(ctx, value).ok()?.shape().to_vec())
}

fn dtype(ctx: &Context, value: Value) -> Option<DType> {
    Some(TensorType::of_value(ctx, value).ok()?.dtype())
}
