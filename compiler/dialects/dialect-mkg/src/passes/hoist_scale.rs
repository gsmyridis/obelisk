//! AR1: hoist a scale that is constant along `K` past a matmul.
//!
//! ```text
//! sum_k (s[m] * x[m,k]) * W[k,n]  ==  s[m] * sum_k x[m,k] * W[k,n]
//! ```
//!
//! For RMSNorm, `s = inv_rms` is itself a sum over `k`. Before the rewrite the
//! matmul cannot start until that sum is complete, so a kernel would stream
//! `K` twice. After it, both sums run in the same pass and `s` is applied to
//! the accumulator at the end.
//!
//! The same holds for any other op that is a sum of products over `k`, such as `mkg.vecmat`
//! ([`ProductOpInterface`](crate::interfaces::ProductOpInterface)). Below, "matmul" stands for all
//! of them.
//!
//! The identity holds over the reals but not in floating point: `x` is no
//! longer rounded to `bf16` after normalisation. That is why this is a
//! separate, optional pass.

use std::collections::{HashMap, HashSet};

use common::{DType, TypeExt};
use pliron::{
    context::{Context, Ptr},
    irbuild::IRStatus,
    linked_list::{ContainsLinkedList, LinkedList},
    op::Op,
    operation::Operation,
    result::Result,
    value::Value,
};

use super::{broadcast_factors, cleanup, insert_like, is_product, product_of};
use crate::{
    ops::{BroadcastOp, CastOp, GraphOp, MulOp},
    types::TensorType,
};

/// Guards for [`hoist_scales`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HoistScaleOptions {
    /// Allow the rewrite when the scaled value is cast to `f16` on its way to
    /// the matmul. The unscaled one then has to fit `f16`'s range (65504),
    /// which nothing here can check.
    pub allow_f16: bool,
}

/// Applies AR1 wherever it is legal, until nothing changes.
///
/// A scale `s` in `mul(y, broadcast(s))` is hoisted when:
/// - the broadcast repeats `s` along the last dimension, the one a matmul
///   contracts on its left operand;
/// - `s` is `f32` or `f64`, so the hoisted product is computed in the
///   precision of the accumulator, before the narrowing cast;
/// - every path from the product leads, through float casts, further multiplications and
///   broadcasts that do not touch the last dimension only, to the left operand of a matmul. Otherwise the
///   original product stays alive and the rewrite would add work;
/// - `y` is not the result of a matmul. A scale on a matmul's result already
///   runs once per output element, after the sum. Hoisting it past the next
///   matmul as well would gain nothing and make `s` cross into that kernel.
pub fn hoist_scales(
    ctx: &mut Context,
    graph: GraphOp,
    opts: HoistScaleOptions,
) -> Result<IRStatus> {
    let mut changed = IRStatus::Unchanged;
    // Dead code that a sweep removes may have been what kept a scale from moving, hence the next
    // sweep. The last condition means each scale moves past at most one matmul, so this terminates.
    while sweep(ctx, graph, opts)? == IRStatus::Changed {
        cleanup(ctx, graph)?;
        changed = IRStatus::Changed;
    }
    Ok(changed)
}

/// Visits every product once, in program order, including those that a hoist adds further down.
fn sweep(ctx: &mut Context, graph: GraphOp, opts: HoistScaleOptions) -> Result<IRStatus> {
    let mut changed = IRStatus::Unchanged;
    let mut next = graph.get_entry_block(ctx).deref(ctx).get_head();
    while let Some(op) = next {
        let site = Operation::get_op::<MulOp>(op, ctx).and_then(|mul| find_site(ctx, mul, opts));
        if let Some(site) = site {
            hoist(ctx, site)?;
            changed = IRStatus::Changed;
        }
        next = op.deref(ctx).get_next();
    }
    Ok(changed)
}

/// One place where the rewrite applies.
struct Site {
    /// The product to bypass, `unscaled * broadcast(scale)`.
    mul: MulOp,
    unscaled: Value,
    scale: BroadcastOp,
    /// Casts, muls and broadcasts between `mul` and the matmuls, each after the one whose result it
    /// uses.
    chain: Vec<Ptr<Operation>>,
    matmuls: Vec<Ptr<Operation>>,
}

/// The rewrite of `mul`, if it is legal for one of its operands.
fn find_site(ctx: &Context, mul: MulOp, opts: HoistScaleOptions) -> Option<Site> {
    broadcast_factors(ctx, mul)
        .into_iter()
        .find_map(|(unscaled, scale)| {
            let (rank, dtype) = rank_and_dtype(ctx, scale.get_result_res(ctx))?;
            let along_k = rank.checked_sub(1)?;
            if !matches!(dtype, DType::F32 | DType::F64)
                || !scale.repeated_dims(ctx).ok()?.contains(&along_k)
                || is_matmul_result(ctx, unscaled)
            {
                return None;
            }
            let LinearUsers { chain, matmuls } = linear_users(ctx, mul, opts)?;
            // A literal-1 `K` in the scale needs an `N` to stretch along.
            if scale.dims(ctx).contains(&along_k)
                && matmuls.iter().any(|m| {
                    let rhs = m.deref(ctx).get_operand(1);
                    rank_and_dtype(ctx, rhs).is_none_or(|(rank, _)| rank < 2)
                })
            {
                return None;
            }
            Some(Site {
                mul,
                unscaled,
                scale,
                chain,
                matmuls,
            })
        })
}

/// Whether `value` is a matmul's result, possibly cast.
fn is_matmul_result(ctx: &Context, mut value: Value) -> bool {
    while let Some(op) = value.defining_op() {
        match Operation::get_op::<CastOp>(op, ctx) {
            Some(cast) => value = cast.get_operand_input(ctx),
            None => return is_product(ctx, op),
        }
    }
    false
}

/// What the uses of a scaled value lead to. See [`Site`].
struct LinearUsers {
    chain: Vec<Ptr<Operation>>,
    matmuls: Vec<Ptr<Operation>>,
}

/// Follows every use of `mul` to matmuls. `None` if some use is not linear in
/// the scaled value, or if there is no matmul at all.
fn linear_users(ctx: &Context, mul: MulOp, opts: HoistScaleOptions) -> Option<LinearUsers> {
    let mut scaled = vec![mul.get_result_res(ctx)];
    let (mut chain, mut matmuls) = (Vec::new(), Vec::new());
    let mut seen = HashSet::new();
    while let Some(value) = scaled.pop() {
        for user in value.uses(ctx) {
            let op = user.user_op();
            // Two scaled operands would hold the scale squared.
            if !seen.insert(op) {
                return None;
            }
            if let Some(cast) = Operation::get_op::<CastOp>(op, ctx) {
                // The range is checked here and not at the matmul: `mul` is `f32` or wider,
                // so only a cast can narrow it, and a later cast may widen it again.
                let (_, dtype) = rank_and_dtype(ctx, cast.get_result_res(ctx))?;
                let in_range = match dtype {
                    DType::BF16 | DType::F32 | DType::F64 => true,
                    DType::F16 => opts.allow_f16,
                    _ => false,
                };
                if !in_range {
                    return None;
                }
                scaled.push(cast.get_result_res(ctx));
                chain.push(op);
            } else if let Some(m) = Operation::get_op::<MulOp>(op, ctx) {
                scaled.push(m.get_result_res(ctx));
                chain.push(op);
            } else if let Some(b) = Operation::get_op::<BroadcastOp>(op, ctx) {
                if !keeps_last_dim(ctx, b) {
                    return None;
                }
                scaled.push(b.get_result_res(ctx));
                chain.push(op);
            } else {
                if !is_product(ctx, op) || op.deref(ctx).get_operand(0) != value {
                    return None;
                }
                matmuls.push(op);
            }
        }
    }
    (!matmuls.is_empty()).then_some(LinearUsers { chain, matmuls })
}

/// Whether the last dimension of the operand of `broadcast` is the last one of its result too, with
/// the same size.
pub(super) fn keeps_last_dim(ctx: &Context, broadcast: BroadcastOp) -> bool {
    let rank = rank_and_dtype(ctx, broadcast.get_result_res(ctx)).map(|(rank, _)| rank);
    let last = rank.and_then(|rank| rank.checked_sub(1));
    last.is_some()
        && broadcast.dims(ctx).last().copied() == last
        && broadcast
            .repeated_dims(ctx)
            .is_ok_and(|repeated| !repeated.contains(&last.expect("checked above")))
}

/// Adds the hoisted ops and erases those they replace. Only `site.mul` stays, without uses, so that
/// [`sweep`] can go on from it.
fn hoist(ctx: &mut Context, site: Site) -> Result<()> {
    // For each scaled value, its unscaled counterpart, and which of its dimensions those of the
    // scale are.
    let mut unscaled = HashMap::from([(
        site.mul.get_result_res(ctx),
        (site.unscaled, site.scale.dims(ctx)),
    )]);

    for &op in &site.chain {
        let (new, dims) = if let Some(cast) = Operation::get_op::<CastOp>(op, ctx) {
            let (from, dims) = unscaled[&cast.get_operand_input(ctx)].clone();
            let dtype = TensorType::of_value(ctx, cast.get_result_res(ctx))?.dtype();
            let new = match undo_widening(ctx, from, dtype)? {
                Some(original) => original,
                None => {
                    let new = CastOp::new(ctx, from, dtype)?;
                    insert_like(ctx, new.get_operation(), op, op);
                    new.get_result_res(ctx)
                }
            };
            (new, dims)
        } else if let Some(broadcast) = Operation::get_op::<BroadcastOp>(op, ctx) {
            let (from, dims) = unscaled[&broadcast.get_operand_input(ctx)].clone();
            let shape = TensorType::of_value(ctx, broadcast.get_result_res(ctx))?
                .shape()
                .to_vec();
            let to = broadcast.dims(ctx);
            let new = BroadcastOp::new(ctx, from, shape, to.clone())?;
            insert_like(ctx, new.get_operation(), op, op);
            let dims = dims.into_iter().map(|d| to[d]).collect();
            (new.get_result_res(ctx), dims)
        } else {
            let mul = Operation::get_op::<MulOp>(op, ctx).expect("the chain has no other op");
            let mut dims = Vec::new();
            let [l, r] = [mul.get_operand_lhs(ctx), mul.get_operand_rhs(ctx)].map(|v| {
                let Some((from, scale_dims)) = unscaled.get(&v) else {
                    return v;
                };
                dims.clone_from(scale_dims);
                *from
            });
            let new = MulOp::new(ctx, l, r)?;
            insert_like(ctx, new.get_operation(), op, op);
            (new.get_result_res(ctx), dims)
        };
        let old = op.deref(ctx).get_result(0);
        unscaled.insert(old, (new, dims));
    }

    let scale = site.scale.get_operand_input(ctx);
    let scale_dtype = TensorType::of_value(ctx, scale)?.dtype();
    let scale_op = site.mul.get_operation();
    for op in site.matmuls {
        let (lhs, scale_dims) = unscaled[&op.deref(ctx).get_operand(0)].clone();
        let (rhs, result) = (op.deref(ctx).get_operand(1), op.deref(ctx).get_result(0));
        let (shape, dtype) = {
            let res = TensorType::of_value(ctx, result)?;
            (res.shape().to_vec(), res.dtype())
        };
        let lhs_rank = TensorType::of_value(ctx, lhs)?.rank();
        let rhs_has_n = TensorType::of_value(ctx, rhs)?.rank() >= 2;

        let acc = product_of(ctx, op, lhs, rhs, scale_dtype)?;
        insert_like(ctx, acc, op, op);
        let acc = acc.deref(ctx).get_result(0);

        let dims = result_dims(&scale_dims, lhs_rank, shape.len(), rhs_has_n);
        let scale = BroadcastOp::new(ctx, scale, shape, dims)?;
        insert_like(ctx, scale.get_operation(), op, scale_op);
        let scale = scale.get_result_res(ctx);
        let scaled = MulOp::new(ctx, acc, scale)?;
        insert_like(ctx, scaled.get_operation(), op, scale_op);
        let mut new_result = scaled.get_result_res(ctx);
        if dtype != scale_dtype {
            let cast = CastOp::new(ctx, new_result, dtype)?;
            insert_like(ctx, cast.get_operation(), op, op);
            new_result = cast.get_result_res(ctx);
        }
        result.replace_all_uses_with(ctx, &new_result);
        Operation::erase(op, ctx);
    }
    for &op in site.chain.iter().rev() {
        Operation::erase(op, ctx);
    }
    Ok(())
}

/// Where each dimension of the scale lands in the matmul's result.
///
/// `[.., M, K] @ [.., K, N] -> [.., M, N]`: every left dimension but `K` keeps
/// its distance from `M`. A scale that has `K` as a literal `1` stretches
/// along `N` instead. `[.., K] x [.., K, N] -> [.., N]` is the same with batch dimensions in the
/// place of `M`.
fn result_dims(dims: &[usize], lhs_rank: usize, res_rank: usize, rhs_has_n: bool) -> Vec<usize> {
    let k = lhs_rank - 1;
    let left = res_rank - usize::from(rhs_has_n);
    dims.iter().map(|&d| d + left - k).collect()
}

/// If `value` is `cast(x)` that only widened `x` from `dtype`, returns `x`:
/// casting back is exact, so the pair is a no-op.
fn undo_widening(ctx: &Context, value: Value, dtype: DType) -> Result<Option<Value>> {
    let Some(cast) = value
        .defining_op()
        .and_then(|op| Operation::get_op::<CastOp>(op, ctx))
    else {
        return Ok(None);
    };
    let original = cast.get_operand_input(ctx);
    let from = TensorType::of_value(ctx, original)?.dtype();
    let to = TensorType::of_value(ctx, value)?.dtype();
    let widens = match from {
        DType::F16 | DType::BF16 => matches!(to, DType::F32 | DType::F64),
        DType::F32 => to == DType::F64,
        _ => false,
    };
    Ok((widens && from == dtype).then_some(original))
}

/// The rank and dtype of `value`, or `None` if it is not a tensor.
fn rank_and_dtype(ctx: &Context, value: Value) -> Option<(usize, DType)> {
    let ty = TensorType::of_value(ctx, value).ok()?;
    Some((ty.rank(), ty.dtype()))
}
