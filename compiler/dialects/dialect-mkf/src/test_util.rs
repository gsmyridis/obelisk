//! Fixtures shared by the unit tests of this crate.

use dialect_mkg::ops::GraphOp;
use pliron::{
    common_traits::Verify, context::Context, op::Op, operation::Operation,
    parsable::parse_from_str, result::ExpectOk,
};

use crate::ops::KernelOp;

/// Parses an `mkg.graph`, after replacing each `(name, text)` of `aliases` in `text`. Later
/// aliases may appear in the replacements of earlier ones. The graph is not verified.
pub fn parse_graph(ctx: &mut Context, text: &str, aliases: &[(&str, &str)]) -> GraphOp {
    let text = aliases
        .iter()
        .fold(text.to_string(), |text, (name, to)| text.replace(name, to));
    let op = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph")
}

/// Verifies `graph` and everything in it.
pub fn verify(ctx: &Context, graph: GraphOp) {
    graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
}

/// The kernels of `graph`, in order.
pub fn kernels(ctx: &Context, graph: GraphOp) -> Vec<KernelOp> {
    graph
        .get_entry_block(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<KernelOp>(op, ctx))
        .collect()
}

/// The names of the ops in the body of `kernel`, without the `mkf.` and the final yield.
pub fn body_op_names(ctx: &Context, kernel: KernelOp) -> Vec<String> {
    kernel
        .body_ops(ctx)
        .into_iter()
        .map(|op| Operation::get_opid(op, ctx).name.to_string())
        .collect()
}
