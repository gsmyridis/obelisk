//! Graphs that the tests of every later stage start from. Only for tests: it panics on failure.

use pliron::{context::Context, operation::Operation, parsable::parse_from_str, result::ExpectOk};

use crate::{
    ops::GraphOp,
    passes::{InitSplit, RewriteOptions, rewrite_graph, split_init},
};

/// The pre-norm SwiGLU block of Qwen3-1.7B as the front end traces it, after
/// [`rewrite_graph`] and [`split_init`](fn@crate::passes::split_init): a shared starting point for the tests
/// of every later stage.
///
/// # Panics
///
/// Panics if a pass fails.
pub fn swiglu_fixture(ctx: &mut Context) -> (GraphOp, InitSplit) {
    let text = include_str!("../testdata/swiglu.mkg");
    let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
    let graph = Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph");
    let params = [false, true, true, true, true];
    rewrite_graph(ctx, graph, &params, &RewriteOptions::default()).expect_ok(ctx);
    let split = split_init(ctx, graph, &params)
        .expect_ok(ctx)
        .expect("the gain folds into the weights");
    (graph, split)
}
