//! Checks each pass by evaluating the graph before and after it.
//!
//! The evaluator works in `f64` and ignores dtypes, so it checks the algebra
//! and the dimension maps, not the rounding, which AR1 and AR2 do change.

use super::*;
use crate::{
    ops::{
        AddOp, CastOp, ConstOp, MatmulOp, OutputOp, ReduceOp, RsqrtOp, SiluOp, TakeOp, VecmatOp,
    },
    types::TensorType,
};
use common::{Combiner, Dim, TypeExt};
use pliron::{
    common_traits::Verify, parsable::parse_from_str, printable::Printable, result::ExpectOk,
};
use rstest::rstest;
use std::collections::HashMap;

/// The size every symbolic dimension takes in these tests.
const SYMBOL: usize = 3;

#[derive(Debug, Clone)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    fn build(shape: Vec<usize>, f: impl Fn(&[usize]) -> f64) -> Self {
        let len = shape.iter().product();
        let data = (0..len).map(|flat| f(&unflatten(flat, &shape))).collect();
        Self { shape, data }
    }

    /// Reads one element. An index along a size-1 dimension reads element 0.
    fn at(&self, index: &[usize]) -> f64 {
        let flat = self
            .shape
            .iter()
            .zip(index)
            .fold(0, |acc, (&n, &i)| acc * n + if n == 1 { 0 } else { i });
        self.data[flat]
    }
}

fn unflatten(flat: usize, shape: &[usize]) -> Vec<usize> {
    let (mut rest, mut index) = (flat, vec![0; shape.len()]);
    for (i, &n) in index.iter_mut().zip(shape).rev() {
        (*i, rest) = (rest % n, rest / n);
    }
    index
}

fn shape_of(ctx: &Context, value: Value) -> Vec<usize> {
    let ty = TensorType::of_value(ctx, value).expect_ok(ctx);
    let size = |d: &Dim| match d {
        Dim::Static(n) => usize::try_from(*n).unwrap(),
        Dim::Symbolic(_) => SYMBOL,
    };
    ty.shape().iter().map(size).collect()
}

/// Distinct, non-symmetric values, so swapped dimensions change the result.
fn inputs(ctx: &Context, graph: GraphOp) -> Vec<Tensor> {
    let args: Vec<_> = graph.get_entry_block(ctx).deref(ctx).arguments().collect();
    args.iter()
        .enumerate()
        .map(|(n, &arg)| {
            Tensor::build(shape_of(ctx, arg), |ix| {
                let mix = ix.iter().fold(n + 1, |acc, i| acc * 7 + i + 1);
                (mix as f64 * 0.7).sin() + 0.1
            })
        })
        .collect()
}

fn eval(ctx: &Context, graph: GraphOp, inputs: &[Tensor]) -> Vec<Tensor> {
    let entry = graph.get_entry_block(ctx);
    let mut env: HashMap<Value, Tensor> = entry
        .deref(ctx)
        .arguments()
        .zip(inputs.iter().cloned())
        .collect();
    for op in entry.iter(ctx) {
        let opds: Vec<Tensor> = op.deref(ctx).operands().map(|v| env[&v].clone()).collect();
        if Operation::is_op::<OutputOp>(op, ctx) {
            return opds;
        }
        let res = op.deref(ctx).get_result(0);
        let shape = shape_of(ctx, res);
        let out = if let Some(c) = Operation::get_op::<ConstOp>(op, ctx) {
            Tensor::build(shape, |_| c.value(ctx))
        } else if let Some(b) = Operation::get_op::<BroadcastOp>(op, ctx) {
            let dims = b.dims(ctx);
            Tensor::build(shape, |ix| {
                opds[0].at(&dims.iter().map(|&d| ix[d]).collect::<Vec<_>>())
            })
        } else if let Some(r) = Operation::get_op::<ReduceOp>(op, ctx) {
            let Combiner::Add = r.combiner(ctx);
            let dims = r.dims(ctx);
            let mut out = Tensor::build(shape.clone(), |_| 0.0);
            for (flat, v) in opds[0].data.iter().enumerate() {
                let index = unflatten(flat, &opds[0].shape);
                let cell = (0..index.len())
                    .filter(|d| !dims.contains(d))
                    .fold(0, |acc, d| acc * opds[0].shape[d] + index[d]);
                out.data[cell] += v;
            }
            out
        } else if Operation::is_op::<MatmulOp>(op, ctx) {
            // `[.., M, K] @ [K, N]` or `[.., M, K] @ [K]`.
            let (a, b) = (&opds[0], &opds[1]);
            assert!(b.shape.len() <= 2, "the evaluator has no batched rhs");
            Tensor::build(shape, |ix| {
                let (left, n) = ix.split_at(a.shape.len() - 1);
                (0..b.shape[0])
                    .map(|k| a.at(&[left, &[k]].concat()) * b.at(&[&[k], n].concat()))
                    .sum()
            })
        } else if Operation::is_op::<VecmatOp>(op, ctx) {
            let (a, b) = (&opds[0], &opds[1]);
            Tensor::build(shape, |ix| {
                let (batch, n) = ix.split_at(a.shape.len() - 1);
                (0..a.shape[batch.len()])
                    .map(|k| a.at(&[batch, &[k]].concat()) * b.at(&[batch, &[k], n].concat()))
                    .sum()
            })
        } else if Operation::is_op::<TakeOp>(op, ctx) {
            let (x, indices) = (&opds[0], &opds[1]);
            Tensor::build(shape, |ix| {
                let (at, slice) = ix.split_at(indices.shape.len());
                // The generated inputs are small numbers, so this makes a valid index of them.
                let index = (indices.at(at).abs() * 1000.0) as usize % x.shape[0];
                x.at(&[&[index], slice].concat())
            })
        } else {
            let f: fn(&[f64]) -> f64 = if Operation::is_op::<CastOp>(op, ctx) {
                |x| x[0]
            } else if Operation::is_op::<SiluOp>(op, ctx) {
                |x| x[0] / (1.0 + (-x[0]).exp())
            } else if Operation::is_op::<RsqrtOp>(op, ctx) {
                |x| 1.0 / x[0].sqrt()
            } else if Operation::is_op::<MulOp>(op, ctx) {
                |x| x[0] * x[1]
            } else if Operation::is_op::<AddOp>(op, ctx) {
                |x| x[0] + x[1]
            } else {
                panic!("the evaluator does not know this op")
            };
            Tensor::build(shape, |ix| {
                f(&opds.iter().map(|t| t.at(ix)).collect::<Vec<_>>())
            })
        };
        env.insert(res, out);
    }
    unreachable!("mkg.graph ends in mkg.output")
}

fn assert_close(actual: &[Tensor], expected: &[Tensor]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.shape, e.shape);
        for (x, y) in a.data.iter().zip(&e.data) {
            assert!((x - y).abs() < 1e-9 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }
}

/// Parses `body` as a graph. Shorthand: `t[..]:dt` is a tensor type.
fn parse_graph(ctx: &mut Context, inputs: &[&str], result: &str, body: &str) -> GraphOp {
    let ty = |s: &str| {
        let (shape, dtype) = s.split_once(':').expect("[shape]:dtype");
        format!("mkg.tensor <{shape}, {dtype}, gpu:0>")
    };
    let args: Vec<String> = inputs
        .iter()
        .enumerate()
        .map(|(i, t)| format!("a{i}: {}", ty(t)))
        .collect();
    let types: Vec<String> = inputs.iter().map(|t| ty(t)).collect();
    let mut text = body.to_string();
    while let Some(start) = text.find("t[") {
        let end = start
            + text[start..]
                .find([' ', ')', '\n'])
                .expect("types are followed by a space, `)` or newline");
        let full = ty(text[start + 1..end].trim_end_matches(';'));
        text.replace_range(start..end, &full);
    }
    let text = format!(
        "mkg.graph @g: builtin.function <({}) -> ({})> {{ ^entry({}):\n{text}\n}}",
        types.join(", "),
        ty(result),
        args.join(", "),
    );
    let op = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    op.deref(ctx).verify(ctx).expect_ok(ctx);
    Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph")
}

fn count<T: Op>(ctx: &Context, graph: GraphOp) -> usize {
    graph
        .get_entry_block(ctx)
        .iter(ctx)
        .filter(|&op| Operation::is_op::<T>(op, ctx))
        .count()
}

/// RMSNorm in front of two matmuls, as `nn.SwiGLU` traces it.
const NORM_MATMUL: &str = "
    xf = mkg.cast (a0) : (t[B,8]:bf16 ) -> (t[B,8]:f32 );
    sq = mkg.mul (xf, xf) : t[B,8]:f32 ;
    ss = mkg.reduce <add> (sq) dims [1] : (t[B,8]:f32 ) -> (t[B]:f32 );
    c = mkg.const <0.001> : t[]:f32 ;
    cb = mkg.broadcast (c) dims [] : (t[]:f32 ) -> (t[B]:f32 );
    v = mkg.add (ss, cb) : t[B]:f32 ;
    inv = mkg.rsqrt (v) : t[B]:f32 ;
    invb = mkg.broadcast (inv) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
    xn = mkg.mul (xf, invb) : t[B,8]:f32 ;
    xb = mkg.cast (xn) : (t[B,8]:f32 ) -> (t[B,8]:bf16 );
    gb = mkg.broadcast (a1) dims [1] : (t[8]:bf16 ) -> (t[B,8]:bf16 );
    xg = mkg.mul (xb, gb) : t[B,8]:bf16 ;
    h1 = mkg.matmul (xg, a2) : (t[B,8]:bf16 , t[8,5]:bf16 ) -> (t[B,5]:bf16 );
    h2 = mkg.matmul (xg, a3) : (t[B,8]:bf16 , t[8,5]:bf16 ) -> (t[B,5]:bf16 );
    s = mkg.silu (h1) : t[B,5]:bf16 ;
    y = mkg.mul (s, h2) : t[B,5]:bf16 ;
    mkg.output (y)";
const NORM_MATMUL_INPUTS: [&str; 4] = ["[B,8]:bf16", "[8]:bf16", "[8,5]:bf16", "[8,5]:bf16"];

/// The whole `mkg` pipeline on RMSNorm + gated matmuls: the matmuls read `x`
/// itself, the init graph owns the gain, and the composition computes the
/// original function.
#[test]
fn rewrites_and_split_preserve_norm_matmul() {
    let ctx = &mut Context::new();
    let g = parse_graph(ctx, &NORM_MATMUL_INPUTS, "[B,5]:bf16", NORM_MATMUL);
    let args = inputs(ctx, g);
    let expected = eval(ctx, g, &args);
    let params = [false, true, true, true];

    rewrite_graph(ctx, g, &params, &RewriteOptions::default()).expect_ok(ctx);
    g.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    assert_close(&eval(ctx, g, &args), &expected);

    let split = split_init(ctx, g, &params)
        .expect_ok(ctx)
        .expect("the folded weights are fixed");
    for graph in [g, split.init] {
        graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    }
    assert_eq!(split.init_inputs, [1, 2, 3]);
    assert_eq!(
        split.main_inputs,
        [
            InputSource::Original(0),
            InputSource::Init(0),
            InputSource::Init(1)
        ]
    );
    let init_args: Vec<_> = split.init_inputs.iter().map(|&i| args[i].clone()).collect();
    let stored = eval(ctx, split.init, &init_args);
    let main_args: Vec<_> = split
        .main_inputs
        .iter()
        .map(|s| match *s {
            InputSource::Original(i) => args[i].clone(),
            InputSource::Init(i) => stored[i].clone(),
        })
        .collect();
    assert_close(&eval(ctx, g, &main_args), &expected);

    // The point of the rewrites: both matmuls read the raw input.
    let x = g.get_entry_block(ctx).deref(ctx).get_argument(0);
    let lhs: Vec<_> = g
        .get_entry_block(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<MatmulOp>(op, ctx))
        .map(|m| m.get_operand_lhs(ctx))
        .collect();
    assert_eq!(lhs, [x, x]);
}

/// One expert per slot: normalized rows, repeated for each of 2 slots, times the weights that `a3`
/// selects.
const EXPERTS: &str = "
    ib = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
    xf = mkg.cast (a0) : (t[B,8]:bf16 ) -> (t[B,8]:f32 );
    xn = mkg.mul (xf, ib) : t[B,8]:f32 ;
    xb = mkg.cast (xn) : (t[B,8]:f32 ) -> (t[B,8]:bf16 );
    gb = mkg.broadcast (a2) dims [1] : (t[8]:bf16 ) -> (t[B,8]:bf16 );
    xg = mkg.mul (xb, gb) : t[B,8]:bf16 ;
    xs = mkg.broadcast (xg) dims [0,2] : (t[B,8]:bf16 ) -> (t[B,2,8]:bf16 );
    we = mkg.take (a4, a3) : (t[4,8,5]:bf16 , t[B,2]:si32 ) -> (t[B,2,8,5]:bf16 );
    y = mkg.vecmat (xs, we) : (t[B,2,8]:bf16 , t[B,2,8,5]:bf16 ) -> (t[B,2,5]:bf16 );
    mkg.output (y)";

/// Catches a rewrite that stops at the broadcast or the selection, a scale that lands on the slots
/// instead of the rows, and a gain that multiplies the experts instead of `K`.
#[test]
fn rewrites_reach_through_a_selection_of_weights() {
    let ctx = &mut Context::new();
    let types = [
        "[B,8]:bf16",
        "[B]:f32",
        "[8]:bf16",
        "[B,2]:si32",
        "[4,8,5]:bf16",
    ];
    let g = parse_graph(ctx, &types, "[B,2,5]:bf16", EXPERTS);
    let args = inputs(ctx, g);
    let expected = eval(ctx, g, &args);
    let params = [false, false, true, false, true];

    rewrite_graph(ctx, g, &params, &RewriteOptions::default()).expect_ok(ctx);
    g.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    assert_close(&eval(ctx, g, &args), &expected);

    // The product reads the raw rows, and the gain is in the stored weight.
    let split = split_init(ctx, g, &params)
        .expect_ok(ctx)
        .expect("a weight");
    assert_eq!(split.init_inputs, [2, 4]);
    let entry = g.get_entry_block(ctx);
    let mut products = entry.iter(ctx).filter(|&op| is_product(ctx, op));
    let lhs = products
        .next()
        .expect("one product")
        .deref(ctx)
        .get_operand(0);
    let repeat = lhs.defining_op().expect("a broadcast");
    let x = entry.deref(ctx).get_argument(0);
    assert_eq!(repeat.deref(ctx).get_operand(0), x);
}

/// Every op of the rewritten graph keeps its attributes through its text form.
#[test]
fn rewritten_graph_parses_back() {
    let ctx = &mut Context::new();
    let g = parse_graph(ctx, &NORM_MATMUL_INPUTS, "[B,5]:bf16", NORM_MATMUL);
    let args = inputs(ctx, g);
    rewrite_graph(
        ctx,
        g,
        &[false, true, true, true],
        &RewriteOptions::default(),
    )
    .expect_ok(ctx);

    let text = g.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    parsed.deref(ctx).verify(ctx).expect_ok(ctx);
    let parsed = Operation::get_op::<GraphOp>(parsed, ctx).expect("an mkg.graph");
    assert_close(&eval(ctx, parsed, &args), &eval(ctx, g, &args));
}

/// The scale's dimension map through a batched matmul, a matmul with a vector,
/// and for a scale that keeps `K` as a literal 1.
#[rstest]
#[case::batched(
    &["[2,B,8]:f32", "[2,B]:f32", "[8,5]:f32"], "[2,B,5]:f32",
    "sb = mkg.broadcast (a1) dims [0,1] : (t[2,B]:f32 ) -> (t[2,B,8]:f32 );
     xs = mkg.mul (sb, a0) : t[2,B,8]:f32 ;
     y = mkg.matmul (xs, a2) : (t[2,B,8]:f32 , t[8,5]:f32 ) -> (t[2,B,5]:f32 );
     mkg.output (y)"
)]
#[case::rhs_vector(
    &["[B,8]:f32", "[B]:f32", "[8]:f32"], "[B]:f32",
    "sb = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     y = mkg.matmul (xs, a2) : (t[B,8]:f32 , t[8]:f32 ) -> (t[B]:f32 );
     mkg.output (y)"
)]
#[case::keepdims(
    &["[B,8]:f32", "[B,1]:f32", "[8,5]:f32"], "[B,5]:f32",
    "sb = mkg.broadcast (a1) dims [0,1] : (t[B,1]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     y = mkg.matmul (xs, a2) : (t[B,8]:f32 , t[8,5]:f32 ) -> (t[B,5]:f32 );
     mkg.output (y)"
)]
fn hoisting_maps_scale_dimensions(
    #[case] types: &[&str],
    #[case] result: &str,
    #[case] body: &str,
) {
    let ctx = &mut Context::new();
    let g = parse_graph(ctx, types, result, body);
    let args = inputs(ctx, g);
    let expected = eval(ctx, g, &args);

    let status = hoist_scales(ctx, g, HoistScaleOptions::default()).expect_ok(ctx);

    assert_eq!(status, IRStatus::Changed);
    g.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);
    assert_close(&eval(ctx, g, &args), &expected);
}

/// Each case breaks one precondition of AR1; hoisting would change the result
/// or, for `f16`, may overflow.
#[rstest]
#[case::varies_along_k(
    &["[B,8]:f32", "[8]:f32", "[8,8]:f32"],
    "sb = mkg.broadcast (a1) dims [1] : (t[8]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     y = mkg.matmul (xs, a2) : (t[B,8]:f32 , t[8,8]:f32 ) -> (t[B,8]:f32 );
     mkg.output (y)"
)]
#[case::nonlinear_between(
    &["[B,8]:f32", "[B]:f32", "[8,8]:f32"],
    "sb = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     h = mkg.silu (xs) : t[B,8]:f32 ;
     y = mkg.matmul (h, a2) : (t[B,8]:f32 , t[8,8]:f32 ) -> (t[B,8]:f32 );
     mkg.output (y)"
)]
#[case::squared(
    &["[B,8]:f32", "[B]:f32", "[8,8]:f32"],
    "sb = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     h = mkg.mul (xs, xs) : t[B,8]:f32 ;
     y = mkg.matmul (h, a2) : (t[B,8]:f32 , t[8,8]:f32 ) -> (t[B,8]:f32 );
     mkg.output (y)"
)]
#[case::f16_range(
    &["[B,8]:f32", "[B]:f32", "[8,8]:f16"],
    "sb = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     h = mkg.cast (xs) : (t[B,8]:f32 ) -> (t[B,8]:f16 );
     y = mkg.matmul (h, a2) : (t[B,8]:f16 , t[8,8]:f16 ) -> (t[B,8]:f32 );
     mkg.output (y)"
)]
#[case::f16_range_before_the_last_cast(
    &["[B,8]:f32", "[B]:f32", "[8,8]:bf16"],
    "sb = mkg.broadcast (a1) dims [0] : (t[B]:f32 ) -> (t[B,8]:f32 );
     xs = mkg.mul (a0, sb) : t[B,8]:f32 ;
     h = mkg.cast (xs) : (t[B,8]:f32 ) -> (t[B,8]:f16 );
     b = mkg.cast (h) : (t[B,8]:f16 ) -> (t[B,8]:bf16 );
     y = mkg.matmul (b, a2) : (t[B,8]:bf16 , t[8,8]:bf16 ) -> (t[B,8]:f32 );
     mkg.output (y)"
)]
fn hoisting_declines(#[case] types: &[&str], #[case] body: &str) {
    let ctx = &mut Context::new();
    let g = parse_graph(ctx, types, "[B,8]:f32", body);
    let status = hoist_scales(ctx, g, HoistScaleOptions::default()).expect_ok(ctx);
    assert_eq!(status, IRStatus::Unchanged);
}

/// A gain that changes on every call must not end up in a stored weight.
#[test]
fn weight_folding_needs_both_factors_to_be_parameters() {
    let ctx = &mut Context::new();
    for params in [[false, false, true], [false, true, false]] {
        let g = parse_graph(
            ctx,
            &["[B,8]:bf16", "[8]:bf16", "[8,5]:bf16"],
            "[B,5]:bf16",
            "gb = mkg.broadcast (a1) dims [1] : (t[8]:bf16 ) -> (t[B,8]:bf16 );
             xg = mkg.mul (a0, gb) : t[B,8]:bf16 ;
             y = mkg.matmul (xg, a2) : (t[B,8]:bf16 , t[8,5]:bf16 ) -> (t[B,5]:bf16 );
             mkg.output (y)",
        );
        let status = fold_weight_scales(ctx, g, &params).expect_ok(ctx);
        assert_eq!(status, IRStatus::Unchanged);
    }
}

/// With AR2 off, the only fixed op is a broadcast of the gain. Storing it
/// would replace an 8-element input by a `[B, 8]` one.
#[test]
fn split_does_not_store_broadcasts() {
    let ctx = &mut Context::new();
    let g = parse_graph(ctx, &NORM_MATMUL_INPUTS, "[B,5]:bf16", NORM_MATMUL);
    let split = split_init(ctx, g, &[false, true, true, true]).expect_ok(ctx);
    assert!(split.is_none());
    assert_eq!(count::<BroadcastOp>(ctx, g), 3);
}
