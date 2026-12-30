//! Fusion: combines two kernels into one, so that the tensor between them is never written to
//! HBM.
//!
//! ```text
//! h = mkf.kernel (x, w)  { contract, cast }        y = mkf.kernel (x, w) { contract, cast, relu }
//! y = mkf.kernel (h)     { relu }             ->
//! ```
//!
//! Three rules decide when:
//!
//! - **SF1, epilogue:** an elementwise consumer joins its producer.
//! - **SF2, prologue:** an elementwise producer joins its consumer.
//! - **SF3, shared stream:** two kernels that reduce over the same axis of the same input
//!   become one kernel that reads the input once.
//!
//! The consumer must be the only user of the producer's result. If there are several, but each could
//! compute the result itself without reading more of HBM, each gets a copy of the producer first.
//!
//! `docs/FusionRules.md` derives them. This file applies them to a graph, `rules.rs` holds the
//! rules themselves, `rewrite.rs` builds the fused kernel, and `remap.rs` translates axes from
//! one kernel to another.

use std::collections::HashSet;

use common::ir::find_producer_in_block;
use dialect_mkg::ops::GraphOp;
use pliron::{
    context::{Context, Ptr},
    irbuild::{
        IRStatus,
        cloning::{IrMapping, clone_operation},
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    op::Op,
    operation::Operation,
    result::Result,
};

use crate::{
    ops::{ContractOp, KernelOp},
    passes::remove_dead_ops,
};

mod remap;
mod rewrite;
mod rules;

#[cfg(test)]
mod tests;

use rewrite::fuse_pair;
use rules::{Rule, is_fusible_edge, match_epilogue, match_prologue, match_shared_stream};

/// The fusion rules in priority order.
///
/// SF1 comes first so that an elementwise op between two reductions joins the
/// one that feeds it. There it runs once per result element; in the prologue of
/// the other it would run again for every tile that reads the element.
const RULES: [Rule; 3] = [match_epilogue, match_prologue, match_shared_stream];

/// Applies the fusion rules to `graph`, which must be valid, until none applies.
///
/// A rule runs only when no earlier rule applies anywhere, and kernels are copied only when none
/// applies. Each fusion removes one kernel. A copy is made only of a result with several users,
/// which has none left afterwards, so this terminates.
pub fn fuse_graph(ctx: &mut Context, graph: GraphOp) -> Result<IRStatus> {
    let dce_status = remove_dead_ops(ctx, graph)?;
    let mut rewriter = IRRewriter::<DummyListener>::default();

    let mut rule = 0;
    while rule < RULES.len() {
        if apply_rule(ctx, &mut rewriter, graph, RULES[rule])? {
            rule = 0;
        } else {
            rule += 1;
        }
        if rule == RULES.len() && copy_shared_producer(ctx, &mut rewriter, graph) {
            rule = 0;
        }
    }
    Ok(dce_status | rewriter.is_modified().into())
}

/// Looks for a kernel whose result has several users that could all compute it themselves, and gives
/// each of them a copy of the kernel, which the rules then fuse with it. Returns whether there was
/// one.
///
/// ```text
/// s = kernel (x) { sum of squares }          s1 = kernel (x) { sum of squares }
/// y = kernel (x, u, s) { contract, mul }     y = kernel (x, u, s1) { contract, mul }
/// z = kernel (x, v, s) { contract, mul }     s2 = kernel (x) { sum of squares }
///                                            z = kernel (x, v, s2) { contract, mul }
/// ```
fn copy_shared_producer(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    graph: GraphOp,
) -> bool {
    let entry = graph.get_entry_block(ctx);
    let shared = entry.iter(ctx).find_map(|op| {
        let producer = Operation::get_op::<KernelOp>(op, ctx)?;
        Some((producer, users_to_copy_for(ctx, producer)?))
    });
    let Some((producer, users)) = shared else {
        return false;
    };
    for (user, opd_idx) in users {
        let mut mapping = IrMapping::new();
        let copy = clone_operation(producer.get_operation(), ctx, rewriter, &mut mapping);
        copy.insert_before(ctx, user);
        let result = copy.deref(ctx).get_result(0);
        Operation::replace_operand(user, ctx, opd_idx, result);
    }
    rewriter.erase_operation(ctx, producer.get_operation());
    true
}

/// The users of `producer`'s result, as ops and operand numbers, if there are several and each
/// should compute the result itself.
///
/// - A rule would fuse each of them with its copy.
/// - Each reads everything that `producer` reads. So the copies add no traffic to HBM, and the
///   result no longer has to be written, waited for and read.
/// - `producer` has no contraction. Repeating one costs as many FLOPs as a whole matmul, while
///   anything else is a few per element that is read.
fn users_to_copy_for(ctx: &Context, producer: KernelOp) -> Option<Vec<(Ptr<Operation>, usize)>> {
    let op = producer.get_operation();
    let multiplies = |&op: &Ptr<Operation>| Operation::is_op::<ContractOp>(op, ctx);
    if op.deref(ctx).get_num_results() != 1 || producer.body_ops(ctx).iter().any(multiplies) {
        return None;
    }
    let uses = op.deref(ctx).get_result(0).uses(ctx);
    if uses.len() < 2 {
        return None;
    }
    let users: Vec<_> = uses
        .into_iter()
        .map(|user| (user.user_op(), user.find_index(ctx)))
        .collect();
    let can_copy = |&(user, opd_idx): &(Ptr<Operation>, usize)| {
        let Some(consumer) = Operation::get_op::<KernelOp>(user, ctx) else {
            return false;
        };
        let reads: Vec<_> = user.deref(ctx).operands().collect();
        op.deref(ctx).operands().all(|v| reads.contains(&v))
            && is_fusible_edge(ctx, producer, consumer, opd_idx)
            && RULES
                .iter()
                .any(|rule| rule(ctx, producer, consumer, opd_idx).is_some())
    };
    users.iter().all(can_copy).then_some(users)
}

/// Tries `rule` once on every kernel that existed when the sweep began, as the consumer.
/// Returns whether anything was fused.
fn apply_rule(
    ctx: &mut Context,
    rewriter: &mut IRRewriter<DummyListener>,
    graph: GraphOp,
    rule: Rule,
) -> Result<bool> {
    let entry = graph.get_entry_block(ctx);
    let ops: Vec<Ptr<Operation>> = entry.iter(ctx).collect();
    // Both kernels of a fused pair are erased, so later steps of this sweep must skip them.
    let mut erased: HashSet<Ptr<Operation>> = HashSet::new();

    for op in ops {
        if erased.contains(&op) {
            continue;
        }
        let Some(consumer) = Operation::get_op::<KernelOp>(op, ctx) else {
            continue;
        };
        let operands: Vec<_> = op.deref(ctx).operands().collect();
        for (opd_idx, value) in operands.into_iter().enumerate() {
            let Some(producer) = find_producer_in_block(ctx, value, entry)
                .and_then(|(producer, _)| Operation::get_op::<KernelOp>(producer, ctx))
            else {
                continue;
            };
            if value.num_uses(ctx) != 1 || !is_fusible_edge(ctx, producer, consumer, opd_idx) {
                continue;
            }
            if let Some(axes) = rule(ctx, producer, consumer, opd_idx) {
                fuse_pair(ctx, rewriter, producer, consumer, opd_idx, &axes)?;
                erased.extend([producer.get_operation(), op]);
                break;
            }
        }
    }
    Ok(!erased.is_empty())
}
