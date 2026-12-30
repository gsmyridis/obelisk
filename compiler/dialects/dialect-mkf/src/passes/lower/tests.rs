use common::{DType, Dim, parse::parse_from_str};
use pliron::result::ExpectOk;
use rstest::rstest;

use super::*;
use crate::{
    attributes::AccessesAttr,
    test_util::{body_op_names, kernels, parse_graph, verify},
};

/// Parses a graph of one matmul.
fn matmul_graph(ctx: &mut Context, lhs: &str, rhs: &str, result: &str) -> GraphOp {
    let types = [lhs, rhs, result].map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(LHS, RHS) -> (RES)> { ^entry(a: LHS, b: RHS):
            y = mkg.matmul (a, b) : (LHS, RHS) -> (RES);
            mkg.output (y)
        }",
        &[("LHS", &types[0]), ("RHS", &types[1]), ("RES", &types[2])],
    )
}

fn lower(ctx: &mut Context, graph: GraphOp) -> Vec<KernelOp> {
    verify(ctx, graph);
    lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    verify(ctx, graph);
    kernels(ctx, graph)
}

/// Catches a dimension of the matmul that gets the wrong axis: vectors have no `m` or `n`, batch
/// dimensions are aligned at the right, and one that is repeated is pinned. The axis sizes are
/// the batch, `m`, `n` and `k`, in this order.
#[rstest]
#[case::lhs_batched("[H, 16, 64]", "[64, 32]", "[H, 16, 32]", "[d0, d1, d3], [d3, d2]", &["H", "16", "32", "64"])]
#[case::rhs_batched("[16, 64]", "[H, 64, 32]", "[H, 16, 32]", "[d1, d3], [d0, d3, d2]", &["H", "16", "32", "64"])]
#[case::batches_of_two_ranks("[5, 16, 64]", "[H, 5, 64, 32]", "[H, 5, 16, 32]", "[d1, d2, d4], [d0, d1, d4, d3]", &["H", "5", "16", "32", "64"])]
#[case::repeated_batch("[1, 16, 64]", "[H, 64, 32]", "[H, 16, 32]", "[0, d1, d3], [d0, d3, d2]", &["H", "16", "32", "64"])]
#[case::unit_batch("[1, 16, 64]", "[1, 64, 32]", "[1, 16, 32]", "[d0, d1, d3], [d0, d3, d2]", &["1", "16", "32", "64"])]
#[case::vector_matrix("[64]", "[64, 32]", "[32]", "[d1], [d1, d0]", &["32", "64"])]
#[case::matrix_vector("[16, 64]", "[64]", "[16]", "[d0, d1], [d1]", &["16", "64"])]
#[case::dot_product("[64]", "[64]", "[]", "[d0], [d0]", &["64"])]
#[case::unit_k("[16, 1]", "[1, 32]", "[16, 32]", "[d0, d2], [d2, d1]", &["16", "32", "1"])]
fn matmul_gets_batch_m_n_k_axes(
    #[case] lhs: &str,
    #[case] rhs: &str,
    #[case] result: &str,
    #[case] in_accesses: &str,
    #[case] sizes: &[&str],
) {
    let ctx = &mut Context::new();
    let [lhs, rhs, result] = [lhs, rhs, result].map(|shape| format!("{shape}, f16"));
    let graph = matmul_graph(ctx, &lhs, &rhs, &result);
    let kernel = lower(ctx, graph)[0];

    let sizes: Vec<Dim> = common::test::parse_dims(sizes);
    assert_eq!(kernel.axis_dims(ctx), Some(sizes));
    let expected = parse_from_str::<AccessesAttr>(ctx, &format!("[{in_accesses}]")).expect_ok(ctx);
    assert_eq!(*kernel.in_maps(ctx), *expected.accesses());
}

/// Catches a cast to the dtype that the sum already has.
#[rstest]
#[case::narrower_result("[B, 32], f16", &["contract", "cast"])]
#[case::same_dtype("[B, 32], f32", &["contract"])]
fn matmul_casts_only_to_another_dtype(#[case] result: &str, #[case] body: &[&str]) {
    let ctx = &mut Context::new();
    let graph = matmul_graph(ctx, "[B, 64], f16", "[64, 32], f16", result);
    let kernel = lower(ctx, graph)[0];
    assert_eq!(body_op_names(ctx, kernel), body);
}

/// Catches summing in the narrow result dtype, which overflows and rounds at every step, instead
/// of casting once at the end.
#[rstest]
#[case::narrow_float_result(DType::F32, DType::F16, DType::F32)]
#[case::small_int_result(DType::SI8, DType::SI8, DType::SI32)]
#[case::wide_result(DType::F16, DType::F64, DType::F64)]
#[case::wide_result_of_other_signedness(DType::UI32, DType::SI64, DType::UI64)]
fn accumulates_no_narrower_than_operands_or_result(
    #[case] input: DType,
    #[case] result: DType,
    #[case] accum: DType,
) {
    assert_eq!(
        LowerOptions::default().accum_dtype_for(input, result),
        accum
    );
}

/// `mkg.matmul` allows operands of two dtypes, but `mkf.contract` does not.
#[test]
fn matmul_of_two_dtypes_is_rejected() {
    let ctx = &mut Context::new();
    let graph = matmul_graph(ctx, "[16, 64], f16", "[64, 32], f32", "[16, 32], f32");
    let err = lower_graph(ctx, graph, &LowerOptions::default()).unwrap_err();
    assert_eq!(
        err.err.downcast_ref::<LowerErr>(),
        Some(&LowerErr::MixedMatmulInputDtypes {
            lhs: DType::F16,
            rhs: DType::F32,
        })
    );
}

/// Catches two tensors swapped in a permutation: the first dimension of the result reads the
/// last of the operand, which is not its own inverse. The transpose in front of the relu folds
/// into the relu's access map; the one that is returned becomes a kernel that copies.
#[test]
fn transpose_folds_into_an_elementwise_reader() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(X) -> (T, T)> { ^entry(x: X):
            t = mkg.transpose (x) perm [2, 0, 1] : (X) -> (T);
            y = mkg.relu (t) : T;
            mkg.output (y, t)
        }",
        &[
            ("X", "mkg.tensor <[A, B, C], f16, gpu:0>"),
            ("T", "mkg.tensor <[C, A, B], f16, gpu:0>"),
        ],
    );
    let lowered = lower(ctx, graph);
    let bodies: Vec<_> = lowered.iter().map(|&k| body_op_names(ctx, k)).collect();
    assert_eq!(bodies, [vec![], vec!["relu".to_string()]]);
    let x = graph.get_entry_block(ctx).deref(ctx).get_argument(0);
    for kernel in lowered {
        assert_eq!(kernel.get_operation().deref(ctx).get_operand(0), x);
        let sizes = ["C", "A", "B"].map(Dim::sym);
        assert_eq!(kernel.axis_dims(ctx), Some(sizes.to_vec()));
    }
}

/// Catches a product that reads the wrong weights: the batch axes must go to the positions, and `K`
/// and `N` to the dimensions of one matrix. Also catches a second copy of `ids` for the bias.
#[test]
fn products_and_sums_read_through_a_selection() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(X, W, C, I) -> (Y)> { ^entry(x: X, w: W, c: C, ids: I):
            xs = mkg.broadcast (x) dims [0, 2] : (X) -> (XS);
            we = mkg.take (w, ids) : (W, I) -> (WE);
            ce = mkg.take (c, ids) : (C, I) -> (Y);
            h = mkg.vecmat (xs, we) : (XS, WE) -> (Y);
            y = mkg.add (h, ce) : Y;
            mkg.output (y)
        }",
        &[
            ("XS", "mkg.tensor <[B, 4, 64], f16, gpu:0>"),
            ("X", "mkg.tensor <[B, 64], f16, gpu:0>"),
            ("WE", "mkg.tensor <[B, 4, 64, 32], f16, gpu:0>"),
            ("W", "mkg.tensor <[8, 64, 32], f16, gpu:0>"),
            ("C", "mkg.tensor <[8, 32], f16, gpu:0>"),
            ("I", "mkg.tensor <[B, 4], si32, gpu:0>"),
            ("Y", "mkg.tensor <[B, 4, 32], f16, gpu:0>"),
        ],
    );
    let lowered = lower(ctx, graph);
    let accesses: Vec<_> = lowered.iter().map(|k| k.in_maps(ctx).to_vec()).collect();
    let expected = [
        "[[d0, d3], [d0, d1], [in1, d3, d2]]",
        "[[d0, d1, d2], [d0, d1], [in1, d2]]",
    ]
    .map(|text| parse_from_str::<AccessesAttr>(ctx, text).expect_ok(ctx));
    assert_eq!(accesses, expected.map(|attr| attr.accesses().to_vec()));

    crate::passes::fuse_graph(ctx, graph).expect_ok(ctx);
    verify(ctx, graph);
    let fused = kernels(ctx, graph);
    let maps: Vec<_> = fused.iter().map(|k| k.in_maps(ctx).to_vec()).collect();
    let expected =
        parse_from_str::<AccessesAttr>(ctx, "[[d0, d3], [d0, d1], [in1, d3, d2], [in1, d2]]")
            .expect_ok(ctx);
    assert_eq!(maps, [expected.accesses().to_vec()]);
}

/// Catches a transpose that is copied through HBM because two kernels read it, so that fusion cannot
/// put it into either of them.
#[test]
fn transpose_folds_into_every_reader() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(X, W) -> (Y, R)> { ^entry(x: X, w: W):
            t = mkg.transpose (w) perm [1, 0] : (W) -> (T);
            y = mkg.matmul (x, t) : (X, T) -> (Y);
            r = mkg.reduce <add> (t) dims [0] : (T) -> (R);
            mkg.output (y, r)
        }",
        &[
            ("X", "mkg.tensor <[M, K], f16, gpu:0>"),
            ("W", "mkg.tensor <[N, K], f16, gpu:0>"),
            ("T", "mkg.tensor <[K, N], f16, gpu:0>"),
            ("Y", "mkg.tensor <[M, N], f16, gpu:0>"),
            ("R", "mkg.tensor <[N], f16, gpu:0>"),
        ],
    );
    let lowered = lower(ctx, graph);
    let accesses: Vec<_> = lowered.iter().map(|k| k.in_maps(ctx).to_vec()).collect();
    let expected = ["[[d0, d2], [d1, d2]]", "[[d0, d1]]"]
        .map(|text| parse_from_str::<AccessesAttr>(ctx, text).expect_ok(ctx));
    assert_eq!(accesses, expected.map(|attr| attr.accesses().to_vec()));
}

/// Catches a field without the axis along which every operand is repeated.
#[test]
fn elementwise_op_on_repeated_values_only_is_rejected() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(S, X) -> (X)> { ^entry(s: S, x: X):
            b = mkg.broadcast (s) dims [0] : (S) -> (X);
            y = mkg.relu (b) : X;
            mkg.output (y)
        }",
        &[
            ("S", "mkg.tensor <[B], f16, gpu:0>"),
            ("X", "mkg.tensor <[B, 64], f16, gpu:0>"),
        ],
    );
    let err = lower_graph(ctx, graph, &LowerOptions::default()).unwrap_err();
    assert!(matches!(
        err.err.downcast_ref::<LowerErr>(),
        Some(LowerErr::BroadcastResult { dim: 1, .. })
    ));
}

/// Catches a second run that touches kernels, and code that needs at least one axis.
#[test]
fn rank_0_relu_lowers_once() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(X) -> (X)> { ^entry(x: X):
            y = mkg.relu (x) : X;
            mkg.output (y)
        }",
        &[("X", "mkg.tensor <[], f16, gpu:0>")],
    );
    assert_eq!(lower(ctx, graph).len(), 1);
    let again = lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    assert_eq!(again, IRStatus::Unchanged);
}
