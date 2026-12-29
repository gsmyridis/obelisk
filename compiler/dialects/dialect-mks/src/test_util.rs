//! Builds the graphs, kernels and schedules of the tests from IR text.
//!
//! Every function panics on invalid input.

use common::parse::parse_from_str;
use dialect_mkf::{
    ops::kernel::KernelOp,
    passes::{LowerOptions, lower_graph},
};
use dialect_mkg::ops::GraphOp;
use pliron::{
    attribute::AttrObj,
    common_traits::Verify,
    context::Context,
    operation::Operation,
    result::{Error, ExpectOk},
};

use crate::attributes::ScheduleAttr;

/// A tensor at the boundary of a kernel: its shape and dtype, and the axes that index it, e.g.
/// `("[B, 4096], f16", "d0, d1")`. An index `inN` is the position that input `N` holds.
pub type Boundary<'a> = (&'a str, &'a str);

/// The boundaries of the matrix product `(x, w) -> y`.
pub const MATMUL_IN: [Boundary; 2] = [
    ("[B, 4096], f16", "d0, d2"),
    ("[4096, 4096], f16", "d2, d1"),
];
pub const MATMUL_OUT: Boundary = ("[B, 4096], f16", "d0, d1");

/// Parses and verifies an `mkg.graph`.
pub fn parse_graph(ctx: &mut Context, text: &str) -> GraphOp {
    let op =
        pliron::parsable::parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
    op.deref(ctx).verify(ctx).expect_ok(ctx);
    Operation::get_op::<GraphOp>(op, ctx).expect("the text is an mkg.graph")
}

/// Parses a kernel, inside a graph of its own. In `body` the inputs are called `in0`, `in1`, ...
pub fn parse_kernel(
    ctx: &mut Context,
    inputs: &[Boundary],
    outputs: &[Boundary],
    body: &str,
) -> KernelOp {
    let types = |tensors: &[Boundary]| {
        list(tensors, |_, (tensor, _)| {
            format!("mkg.tensor <{tensor}, gpu:0>")
        })
    };
    let accesses = |tensors: &[Boundary]| list(tensors, |_, (_, axes)| format!("[{axes}]"));
    let (in_types, out_types) = (types(inputs), types(outputs));
    let (in_accesses, out_accesses) = (accesses(inputs), accesses(outputs));
    let graph_args = list(inputs, |i, (tensor, _)| {
        format!("x{i}: mkg.tensor <{tensor}, gpu:0>")
    });
    let operands = list(inputs, |i, _| format!("x{i}"));
    let results = list(outputs, |i, _| format!("y{i}"));
    let body_args = list(inputs, |i, (tensor, axes)| {
        let (_, dtype) = tensor.rsplit_once(", ").expect("shape, dtype");
        // A read position depends on the axes of the input that holds it.
        let axes = axes.split(", ").map(|axis| match axis.strip_prefix("in") {
            Some(input) => inputs[input.parse::<usize>().expect("inN")].1,
            None => axis,
        });
        let axes: Vec<&str> = axes.collect();
        format!("in{i}: mkf.field <{{{}}}, {dtype}>", axes.join(", "))
    });
    let text = format!(
        "mkg.graph @test: builtin.function <({in_types}) -> ({out_types})>
        {{
          ^entry({graph_args}):
            {results} = mkf.kernel ({operands}) [
              in_accesses: mkf.accesses [{in_accesses}],
              out_accesses: mkf.accesses [{out_accesses}]
            ] : ({in_types}) -> ({out_types})
            {{
              ^body({body_args}):
                {body}
            }};
            mkg.output ({results})
        }}"
    );
    let graph = parse_graph(ctx, &text);
    let kernel = graph.get_entry_block(ctx).iter(ctx).next().unwrap();
    Operation::get_op::<KernelOp>(kernel, ctx).unwrap()
}

fn list(tensors: &[Boundary], item: impl Fn(usize, Boundary) -> String) -> String {
    let items = tensors
        .iter()
        .enumerate()
        .map(|(i, &tensor)| item(i, tensor));
    items.collect::<Vec<_>>().join(", ")
}

/// Two matrix products in a row, lowered to a kernel each. The batch size is symbolic.
pub fn two_matmuls(ctx: &mut Context) -> GraphOp {
    let graph = parse_graph(
        ctx,
        "mkg.graph @two_matmuls: builtin.function <(mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>)>
        {
          ^entry(x: mkg.tensor <[B, 4096], f16, gpu:0>, w1: mkg.tensor <[4096, 4096], f16, gpu:0>, w2: mkg.tensor <[4096, 4096], f16, gpu:0>):
            h = mkg.matmul (x, w1) : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>);
            y = mkg.matmul (h, w2) : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>);
            mkg.output (y)
        }",
    );
    lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    graph
}

/// Parses the clauses of a schedule, e.g. `grid = [d0: 128], stream = [d1: 64]`.
pub fn schedule(ctx: &mut Context, clauses: &str) -> ScheduleAttr {
    let text = format!("mks.schedule <{clauses}>");
    let attr = parse_from_str::<AttrObj>(ctx, &text).expect_ok(ctx);
    attr.downcast_ref::<ScheduleAttr>().unwrap().clone()
}

/// The error inside `err`, which must be an `E`.
pub fn cause<E: std::error::Error + Clone + Send + Sync + 'static>(err: Error) -> E {
    match err.err.downcast_ref::<E>() {
        Some(cause) => cause.clone(),
        None => panic!("unexpected kind of error: {}", err.err),
    }
}
