//! Fusion: combines two kernels into one, so that the tensor between them is never written to
//! HBM.
//!
//! ```text
//! h = mkf.kernel (x, w)  { contract, cast }        y = mkf.kernel (x, w) { contract, cast, relu }
//! y = mkf.kernel (h)     { relu }             ->
//! ```
//!
//! Three rules decide when. In all of them the consumer is the only user of the producer's
//! result:
//!
//! - **SF1, epilogue:** an elementwise consumer joins its producer.
//! - **SF2, prologue:** an elementwise producer joins its consumer.
//! - **SF3, shared stream:** two kernels that reduce over the same axis of the same input
//!   become one kernel that reads the input once.
//!
//! `docs/FusionRules.md` derives them. This file applies them to a graph, `rules.rs` holds the
//! rules themselves, `rewrite.rs` builds the fused kernel, and `remap.rs` translates axes from
//! one kernel to another.

use std::collections::HashSet;

use common::ir::find_producer_in_block;
use dialect_mkg::{ops::GraphOp, passes::expect_graph};
use pliron::{
    context::{Context, Ptr},
    irbuild::{
        IRStatus,
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, Pass, PassResult},
    result::Result,
};

use crate::{ops::KernelOp, passes::remove_dead_ops};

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

/// The pass that runs [`fuse_graph`].
#[derive(Debug, Default)]
pub struct FuseKernels;

impl Pass for FuseKernels {
    fn name(&self) -> &str {
        "fuse-mkf-kernels"
    }

    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let graph = expect_graph(ctx, op, self.name())?;
        let mut result = PassResult::default();
        result.ir_changed = fuse_graph(ctx, graph)?;
        Ok(result)
    }
}

/// Applies the fusion rules to `graph`, which must be valid, until none applies.
///
/// A rule runs only when no earlier rule applies anywhere. Each fusion removes
/// one kernel, so this terminates.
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
    }
    Ok(dce_status | rewriter.is_modified().into())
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
            if !is_fusible_edge(ctx, producer, consumer) {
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
