//! Builds and searches the graphs of the tests. Every function panics on invalid input.

use dialect_mkf::passes::{LowerOptions, fuse_graph, lower_graph};
use dialect_mkg::ops::GraphOp as MkgGraphOp;
use dialect_mks::{ScheduleConfig, passes::schedule_graph};
use pliron::{
    context::Context,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    parsable::parse_from_str,
    printable::Printable,
    result::{Error, ExpectOk},
};

use crate::{ops::GraphOp, verify::verify_mkt_graph};

/// Two matrix products in a row in Stage A.
pub const TWO_LAYER: &str = include_str!("verify/testdata/two_layer.mkt");

/// Parses an `mkt.graph` without verifying it.
pub fn parse_mkt_graph(ctx: &mut Context, text: &str) -> GraphOp {
    let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
    Operation::get_op::<GraphOp>(op, ctx).expect("the text is an mkt.graph")
}

/// Prints `graph`, parses the text and verifies the outcome.
pub fn reparse(ctx: &mut Context, graph: GraphOp) -> GraphOp {
    let text = graph.get_operation().disp(ctx).to_string();
    let graph = parse_mkt_graph(ctx, &text);
    verify_mkt_graph(ctx, graph).expect_ok(ctx);
    graph
}

/// A chain of matrix products `x @ w0 @ w1 ...`, scheduled. The graph returns `outputs`, where the
/// input is called `x` and the products `y0`, `y1`, and so on.
pub fn scheduled_matmuls(
    ctx: &mut Context,
    layers: usize,
    outputs: &[&str],
    config: &ScheduleConfig,
) -> MkgGraphOp {
    let (x, w) = (
        "mkg.tensor <[B, 4096], f16, gpu:0>",
        "mkg.tensor <[4096, 4096], f16, gpu:0>",
    );
    let arg_types = format!("{x}{}", format!(", {w}").repeat(layers));
    let args: String = (0..layers).map(|i| format!(", w{i}: {w}")).collect();
    let products: String = (0..layers)
        .map(|i| {
            let input = i.checked_sub(1).map_or("x".into(), |i| format!("y{i}"));
            format!("y{i} = mkg.matmul ({input}, w{i}) : ({x}, {w}) -> ({x}); ")
        })
        .collect();
    let text = format!(
        "mkg.graph @matmuls: builtin.function <({arg_types}) -> ({})>
        {{
          ^entry(x: {x}{args}):
            {products}
            mkg.output ({})
        }}",
        vec![x; outputs.len()].join(", "),
        outputs.join(", "),
    );
    let op = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    let graph = Operation::get_op::<MkgGraphOp>(op, ctx).expect("the text is an mkg.graph");
    lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    fuse_graph(ctx, graph).expect_ok(ctx);
    schedule_graph(ctx, graph, config).expect_ok(ctx);
    graph
}

/// The ops of kind `O` directly in `graph`.
pub fn ops_of_kind<O: Op>(ctx: &Context, graph: GraphOp) -> Vec<O> {
    let ops = graph.get_entry_block(ctx).deref(ctx).iter(ctx);
    ops.filter_map(|op| Operation::get_op::<O>(op, ctx))
        .collect()
}

/// The error inside `err`, which must be an `E`.
pub fn cause<E: std::error::Error + Clone + Send + Sync + 'static>(err: Error) -> E {
    match err.err.downcast_ref::<E>() {
        Some(cause) => cause.clone(),
        None => panic!("unexpected kind of error: {}", err.err),
    }
}
