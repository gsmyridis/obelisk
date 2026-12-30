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

/// One Task per KV head appends to the caches `k` and `v`. `more` is what else is in the graph.
pub fn attention(more: &str) -> String {
    const ROW: &str = "mkt.gbuffer <[1, 16], f16, gpu:0>";
    const CACHE: &str = "mkt.gbuffer <[32, 16], f16, gpu:0>";
    const QKV: &str = "mkt.gbuffer <[1, 48], f16, gpu:0>";
    const ANGLES: &str = "mkt.gbuffer <[32, 4], f32, gpu:0>";
    const POS: &str = "mkt.gbuffer <[1], si32, gpu:0>";
    format!(
        "mkt.graph @attention <inputs = 7>
{{
  ^graph(qkv: {QKV}, k: {CACHE}, v: {CACHE}, cos: {ANGLES}, sin: {ANGLES}, pos: {POS}, idx: {POS}, out: {ROW}):
    mkt.tasks @attention (qkv, k, v, cos, sin, pos, out) <grid = [1, 2]>
    {{
      ^attention(i: mkt.coord , j: mkt.coord , qkv_: {QKV}, k_: {CACHE}, v_: {CACHE}, cos_: {ANGLES}, sin_: {ANGLES}, pos_: {POS}, out_: {ROW}):
        mkt.decode_attn (qkv_, k_, v_, cos_, sin_, pos_, out_, i, j) <tile_m = 1, config = <heads = 2, kv_heads = 2, head_dim = 8, scale = 0.35, eps = 1e-6>>;
        mkt.yield ()
    }}{more}
}}"
    )
}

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
    parse_scheduled(ctx, &text, config)
}

/// Parses an `mkg.graph`, lowers it to fused kernels and schedules them.
pub fn parse_scheduled(ctx: &mut Context, text: &str, config: &ScheduleConfig) -> MkgGraphOp {
    let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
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
