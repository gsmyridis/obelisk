use common::{Dim, viz::provenance};
use dialect_mkg::test::swiglu_fixture;
use pliron::{
    location::Location, parsable::parse_from_str, printable::Printable, result::ExpectOk,
    value::Value,
};
use rstest::rstest;

use super::{rewrite::fused_loc, rules::reduced_axes, *};
use crate::{
    axis::{AxisId, AxisSet},
    passes::lower_graph,
    test_util::{body_op_names, kernels, parse_graph, verify},
};

const TYPES: [(&str, &str); 5] = [
    ("X", "mkg.tensor <[B, 64], f16, gpu:0>"),
    ("W", "mkg.tensor <[64, 64], f16, gpu:0>"),
    ("S", "mkg.tensor <[B], f16, gpu:0>"),
    ("I", "mkg.tensor <[B], si32, gpu:0>"),
    ("E", "mkg.tensor <[H, B, 64], f16, gpu:0>"),
];

const MLP: &str = "mkg.graph @g: builtin.function <(X, W, W) -> (X)> { ^entry(x: X, u: W, v: W):
        h = mkg.matmul (x, u) : (X, W) -> (X);
        r = mkg.relu (h) : X;
        y = mkg.matmul (r, v) : (X, W) -> (X);
        mkg.output (y)
    }";

/// Lowers and fuses `text`, and returns the kernels.
fn fuse(ctx: &mut Context, text: &str) -> Vec<KernelOp> {
    let graph = parse_graph(ctx, text, &TYPES);
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    verify(ctx, graph);
    fuse_graph(ctx, graph).expect_ok(ctx);
    verify(ctx, graph);
    kernels(ctx, graph)
}

// =======================================================================
// Rules
// =======================================================================

/// SF1 wins over SF2: the relu joins the matmul that feeds it. Also catches a fused kernel whose
/// text does not parse, and a second run that finds something to do.
#[test]
fn relu_joins_the_matmul_in_front() {
    let ctx = &mut Context::new();
    let graph = parse_graph(ctx, MLP, &TYPES);
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Changed);
    assert_eq!(fuse_graph(ctx, graph).expect_ok(ctx), IRStatus::Unchanged);

    let text = graph.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    let parsed = Operation::get_op::<GraphOp>(parsed, ctx).expect("an mkg.graph");
    verify(ctx, parsed);
    let bodies: Vec<_> = kernels(ctx, parsed)
        .into_iter()
        .map(|kernel| body_op_names(ctx, kernel))
        .collect();
    assert_eq!(
        bodies,
        [vec!["contract", "cast", "relu"], vec!["contract", "cast"]]
    );
}

/// The SwiGLU block becomes two kernels, using all three rules. Everything but the down
/// projection runs in one pass over `x`.
///
/// Two, not one: the down projection reduces the axis that the other two produce, so SF3 must
/// decline that edge.
#[test]
fn swiglu_fuses_to_two_kernels() {
    let ctx = &mut Context::new();
    let (graph, _) = swiglu_fixture(ctx);
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    fuse_graph(ctx, graph).expect_ok(ctx);
    verify(ctx, graph);

    let kernels = kernels(ctx, graph);
    let reductions = |kernel: &KernelOp| {
        let names = body_op_names(ctx, *kernel);
        ["contract", "reduce"].map(|name| names.iter().filter(|n| *n == name).count())
    };
    let counts: Vec<_> = kernels.iter().map(reductions).collect();
    assert_eq!(counts, [[2, 1], [1, 0]]);

    // Both kernels read `x` once: the first for everything, the second for the residual add.
    let x = graph.get_entry_block(ctx).deref(ctx).get_argument(0);
    for kernel in &kernels {
        let operands: Vec<Value> = kernel.get_operation().deref(ctx).operands().collect();
        assert_eq!(operands.iter().filter(|&&v| v == x).count(), 1);
        assert_eq!(operands.len(), 3);
    }
    assert_eq!(
        reduced_axes(ctx, kernels[0]),
        AxisSet::singleton(AxisId::id(2))
    );
}

/// `(x * rsqrt(sum_k x^2)) @ w` without scale hoisting. The matmul needs the finished sum, so
/// one kernel would have to read `x` twice.
#[test]
fn shared_stream_declines_dependent_reductions() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X, W) -> (X)> { ^entry(x: X, w: W):
            q = mkg.mul (x, x) : X;
            s = mkg.reduce <add> (q) dims [1] : (X) -> (S);
            i = mkg.rsqrt (s) : S;
            b = mkg.broadcast (i) dims [0] : (S) -> (X);
            n = mkg.mul (x, b) : X;
            y = mkg.matmul (n, w) : (X, W) -> (X);
            mkg.output (y)
        }",
    );
    // The sum with its prologue and epilogue, and the matmul with its own.
    assert_eq!(kernels.len(), 2);
}

/// The sum streams `x` along its columns, but the kernel that uses the sum writes those columns
/// and streams another axis. One kernel would have to do both with one axis.
#[test]
fn shared_stream_declines_another_axis() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X, X, W) -> (X)> { ^entry(x: X, u: X, w: W):
            s = mkg.reduce <add> (x) dims [1] : (X) -> (S);
            b = mkg.broadcast (s) dims [0] : (S) -> (X);
            m = mkg.matmul (u, w) : (X, W) -> (X);
            n = mkg.mul (m, x) : X;
            y = mkg.mul (n, b) : X;
            mkg.output (y)
        }",
    );
    let bodies: Vec<_> = kernels.iter().map(|&k| body_op_names(ctx, k)).collect();
    assert_eq!(
        bodies,
        [vec!["reduce"], vec!["contract", "cast", "mul", "mul"]]
    );
}

/// Catches a sum that gets a kernel, a buffer and an Event of its own because two products of the
/// same rows need it, as the router and the experts of a mixture of experts do.
#[test]
fn a_shared_sum_is_computed_by_each_reader() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X, W, W) -> (X, X)> { ^entry(x: X, u: W, v: W):
            s = mkg.reduce <add> (x) dims [1] : (X) -> (S);
            b = mkg.broadcast (s) dims [0] : (S) -> (X);
            m = mkg.matmul (x, u) : (X, W) -> (X);
            y = mkg.mul (m, b) : X;
            n = mkg.matmul (x, v) : (X, W) -> (X);
            z = mkg.mul (n, b) : X;
            mkg.output (y, z)
        }",
    );
    let bodies: Vec<_> = kernels.iter().map(|&k| body_op_names(ctx, k)).collect();
    let body = vec!["reduce", "contract", "cast", "mul"];
    assert_eq!(bodies, [body.clone(), body]);
}

/// Catches copies that read a tensor from HBM once per reader, where one kernel reads it once.
#[test]
fn a_shared_sum_of_what_the_readers_do_not_read_keeps_its_kernel() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X) -> (S, S)> { ^entry(x: X):
            s = mkg.reduce <add> (x) dims [1] : (X) -> (S);
            y = mkg.relu (s) : S;
            z = mkg.silu (s) : S;
            mkg.output (y, z)
        }",
    );
    assert_eq!(kernels.len(), 3);
}

/// Edges that no rule may fuse.
#[rstest]
// `h` is returned too, so fusing would compute it twice or lose it.
#[case::second_reader(
    "mkg.graph @g: builtin.function <(X, W) -> (X, X)> { ^entry(x: X, w: W):
        h = mkg.matmul (x, w) : (X, W) -> (X);
        r = mkg.relu (h) : X;
        mkg.output (h, r)
    }"
)]
// `h` has no `H` axis, so the fused kernel would repeat the matmul for each `H`.
#[case::consumer_repeats_the_value(
    "mkg.graph @g: builtin.function <(X, W, E) -> (E)> { ^entry(x: X, w: W, e: E):
        h = mkg.matmul (x, w) : (X, W) -> (X);
        b = mkg.broadcast (h) dims [1, 2] : (X) -> (E);
        y = mkg.add (e, b) : E;
        mkg.output (y)
    }"
)]
// The producer writes `[0, d0]` and the consumer reads `[d0, d1]`: `d0` has no counterpart.
#[case::pinned_dimension_read_through_an_axis(
    "mkg.graph @g: builtin.function <(P) -> (P)> { ^entry(x: P):
        h = mkf.kernel (x) [in_accesses: mkf.accesses [[0, d0]], out_accesses: mkf.accesses [[0, d0]]]
            : (P) -> (P) { ^body(a: mkf.field <{d0}, f16>):
            r = mkf.relu (a) : mkf.field <{d0}, f16>;
            mkf.yield (r)
        };
        y = mkf.kernel (h) [in_accesses: mkf.accesses [[d0, d1]], out_accesses: mkf.accesses [[d0, d1]]]
            : (P) -> (P) { ^body(a: mkf.field <{d0, d1}, f16>):
            r = mkf.relu (a) : mkf.field <{d0, d1}, f16>;
            mkf.yield (r)
        };
        mkg.output (y)
    }"
)]
// The fused kernel would have to read positions that it computes itself.
#[case::positions_from_the_producer(
    "mkg.graph @g: builtin.function <(I, W) -> (X)> { ^entry(i: I, w: W):
        j = mkg.add (i, i) : I;
        t = mkg.take (w, j) : (W, I) -> (X);
        y = mkg.relu (t) : X;
        mkg.output (y)
    }"
)]
fn keeps_two_kernels(#[case] text: &str) {
    let ctx = &mut Context::new();
    let text = text.replace("(P)", "(mkg.tensor <[1, 64], f16, gpu:0>)");
    let text = text.replace("x: P", "x: mkg.tensor <[1, 64], f16, gpu:0>");
    assert_eq!(fuse(ctx, &text).len(), 2);
}

/// Catches a dead second reader of `h` that makes its producer look shared, which would block
/// fusion and leave a kernel that writes a buffer nobody reads.
#[test]
fn dead_reader_does_not_block_fusion() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X, W) -> (X)> { ^entry(x: X, w: W):
            h = mkg.matmul (x, w) : (X, W) -> (X);
            d = mkg.relu (h) : X;
            r = mkg.relu (h) : X;
            mkg.output (r)
        }",
    );
    assert_eq!(kernels.len(), 1);
}

// =======================================================================
// Rewriting
// =======================================================================

/// Catches axes that are translated by number instead of by role. `d2` is the reduced `K` in the
/// matmul but the free `N` in the relu behind it, and the last kernel stores transposed.
#[test]
fn translates_colliding_and_transposed_axes() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(IN, WGT) -> (OUT)> { ^entry(x: IN, w: WGT):
            p = mkg.matmul (x, w) : (IN, WGT) -> (MID);
            r = mkg.relu (p) : MID;
            t = mkg.transpose (r) perm [2, 1, 0] : (MID) -> (OUT);
            y = mkg.relu (t) : OUT;
            mkg.output (y)
        }",
        &[
            ("IN", "mkg.tensor <[B, 48, 64], f16, gpu:0>"),
            ("WGT", "mkg.tensor <[1, 64, 32], f16, gpu:0>"),
            ("MID", "mkg.tensor <[B, 48, 32], f16, gpu:0>"),
            ("OUT", "mkg.tensor <[32, 48, B], f16, gpu:0>"),
        ],
    );
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    fuse_graph(ctx, graph).expect_ok(ctx);
    verify(ctx, graph);

    let [fused] = kernels(ctx, graph)[..] else {
        panic!("expected one kernel");
    };
    assert_eq!(
        body_op_names(ctx, fused),
        ["contract", "cast", "relu", "relu"]
    );
    // The size of each dimension of the result, looked up through the fused access map.
    let sizes = fused.axis_dims(ctx).expect("verified");
    let written: Vec<Dim> = fused.out_maps(ctx)[0]
        .axis_ids()
        .into_iter()
        .map(|axis| sizes[axis.index()].clone())
        .collect();
    assert_eq!(written, common::test::parse_dims(&["32", "48", "B"]));
}

/// Catches an input that both kernels read in the same way being loaded twice.
#[test]
fn shared_operand_is_read_once() {
    let ctx = &mut Context::new();
    let kernels = fuse(
        ctx,
        "mkg.graph @g: builtin.function <(X) -> (X)> { ^entry(x: X):
            r = mkg.relu (x) : X;
            y = mkg.add (r, x) : X;
            mkg.output (y)
        }",
    );
    let [fused] = kernels[..] else {
        panic!("expected one kernel, got {}", kernels.len());
    };
    assert_eq!(fused.get_operation().deref(ctx).get_num_operands(), 1);
}

// =======================================================================
// Source locations
// =======================================================================

fn named_loc(name: &str) -> Location {
    Location::Named {
        name: name.to_string(),
        child_loc: Box::new(Location::Unknown),
    }
}

/// Source locations survive lowering and fusion: the fused kernel records both sources, while
/// each body op keeps its own.
#[test]
fn fused_kernel_keeps_the_sources_of_its_ops() {
    let ctx = &mut Context::new();
    let graph = parse_graph(ctx, MLP, &TYPES);
    let entry = graph.get_entry_block(ctx);
    for (op, name) in entry
        .iter(ctx)
        .zip(["matmul1", "relu", "matmul2", "output"])
    {
        op.deref_mut(ctx).set_loc(named_loc(name));
    }
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    fuse_graph(ctx, graph).expect_ok(ctx);

    let sources = |op: Ptr<Operation>| provenance(op.deref(ctx).loc());
    let [fused, single] = kernels(ctx, graph)[..] else {
        panic!("expected two kernels");
    };
    assert_eq!(sources(fused.get_operation()), ["matmul1", "relu"]);
    assert_eq!(sources(single.get_operation()), ["matmul2"]);
    let body: Vec<_> = fused.body_ops(ctx).into_iter().map(sources).collect();
    assert_eq!(body, [["matmul1"], ["matmul1"], ["relu"]]);
}

/// Repeated fusion must not nest `Fused[Fused[..], ..]` or repeat a source, and unknown parts
/// carry no information.
#[test]
fn fused_loc_flattens_dedups_and_drops_unknown() {
    let [a, b, c] = ["a", "b", "c"].map(named_loc);
    let abc = fused_loc(&fused_loc(&a, &b), &c);
    let Location::Fused { locations, .. } = &abc else {
        panic!("expected a fused location, got {abc:?}");
    };
    assert_eq!(locations, &[a.clone(), b, c]);

    assert_eq!(fused_loc(&a, &a), a);
    assert_eq!(fused_loc(&Location::Unknown, &a), a);
}
