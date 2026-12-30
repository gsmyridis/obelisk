use common::test::parse_values;
use pliron::{parsable::parse_from_str, printable::Printable, result::ExpectOk};
use rstest::rstest;

use super::*;
use crate::{
    access::AccessEntry,
    ops::ReluOp,
    test_util::{kernels, parse_graph, verify as verify_graph},
};

/// A graph with one relu kernel. The capitalised words are placeholders, which [`relu_graph`]
/// fills in, so that a test can break one of them.
const RELU: &str = "
    mkg.graph @g: builtin.function <(OPERAND) -> (RESULT)> { ^entry(x: OPERAND):
        y = mkf.kernel (x) [ATTRS] : (OPERAND) -> (RESULT) { ^body(a: ARG):
            BODY
        };
        mkg.output (y)
    }";

fn relu_graph(ctx: &mut Context, changes: &[(&str, &str)]) -> dialect_mkg::ops::GraphOp {
    let defaults = [
        ("OPERAND", "TENSOR"),
        ("RESULT", "TENSOR"),
        (
            "ATTRS",
            "in_accesses: mkf.accesses IN, out_accesses: mkf.accesses OUT",
        ),
        ("ARG", "FIELD"),
        ("BODY", "r = mkf.relu (a) : FIELD; mkf.yield (r)"),
        ("IN", "[[d0, d1]]"),
        ("OUT", "[[d0, d1]]"),
        ("TENSOR", "mkg.tensor <[B, 4096], f16, gpu:0>"),
        ("FIELD", "mkf.field <{d0, d1}, f16>"),
    ];
    parse_graph(ctx, RELU, &[changes, &defaults].concat())
}

fn relu_kernel(ctx: &mut Context, changes: &[(&str, &str)]) -> KernelOp {
    let graph = relu_graph(ctx, changes);
    kernels(ctx, graph)[0]
}

/// Runs only the kernel's own verifier, so that a check of a body op cannot hide it.
fn kernel_err(ctx: &Context, kernel: KernelOp) -> KernelErr {
    let err = kernel.verify(ctx).expect_err("the verifier should reject");
    err.err
        .downcast_ref::<KernelErr>()
        .unwrap_or_else(|| panic!("expected a KernelErr, got: {}", err.err))
        .clone()
}

/// Catches a printed kernel that does not parse, and sizes read from the wrong dimension: the
/// matmul's `d1` is the last dimension of `w`, `d2` the first.
#[test]
fn kernel_roundtrips_and_knows_its_axis_sizes() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(X, W) -> (Y)> { ^entry(x: X, w: W):
            y = mkf.kernel (x, w) [in_accesses: mkf.accesses [[d0, d2], [d2, d1]],
                                   out_accesses: mkf.accesses [[d0, d1]]] : (X, W) -> (Y) {
              ^body(a: mkf.field <{d0, d2}, f16>, b: mkf.field <{d1, d2}, f16>):
                s = mkf.contract (a, b) reduce {d2} : mkf.field <{d0, d1}, f32>;
                mkf.yield (s)
            };
            mkg.output (y)
        }",
        &[
            ("X", "mkg.tensor <[B, 64], f16, gpu:0>"),
            ("W", "mkg.tensor <[64, 32], f16, gpu:0>"),
            ("Y", "mkg.tensor <[B, 32], f32, gpu:0>"),
        ],
    );
    let printed = graph.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
    let parsed = Operation::get_op::<dialect_mkg::ops::GraphOp>(parsed, ctx).expect("a graph");
    verify_graph(ctx, parsed);

    let kernel = kernels(ctx, parsed)[0];
    assert_eq!(
        kernel.axis_dims(ctx),
        Some(vec![Dim::sym("B"), Dim::Static(32), Dim::Static(64)])
    );
    assert!(!kernel.is_elementwise(ctx));
}

/// Catches a field that depends on the order of the dimensions, and a pinned dimension that
/// still gets an axis.
#[rstest]
#[case::transposed("[B, 4096]", "[4096, B]", "[[d0, d1]]", "[[d1, d0]]", "{d0, d1}", &["B", "4096"])]
#[case::pinned("[1, 4096]", "[4096, 1]", "[[0, d0]]", "[[d0, 0]]", "{d0}", &["4096"])]
fn boundary_reorders_and_drops_dimensions(
    #[case] operand: &str,
    #[case] result: &str,
    #[case] read: &str,
    #[case] written: &str,
    #[case] axes: &str,
    #[case] sizes: &[&str],
) {
    let ctx = &mut Context::new();
    let tensor = |shape| format!("mkg.tensor <{shape}, f16, gpu:0>");
    let changes = [
        ("OPERAND", &*tensor(operand)),
        ("RESULT", &*tensor(result)),
        ("BODY", "mkf.yield (a)"),
        ("ARG", &*format!("mkf.field <{axes}, f16>")),
    ];
    let changes = [&changes[..], &[("IN", read), ("OUT", written)]].concat();
    // `ATTRS` holds `IN` and `OUT`, so it is expanded first.
    let attrs = [(
        "ATTRS",
        "in_accesses: mkf.accesses IN, out_accesses: mkf.accesses OUT",
    )];
    let graph = relu_graph(ctx, &[&attrs[..], &changes].concat());

    verify_graph(ctx, graph);
    let kernel = kernels(ctx, graph)[0];
    assert_eq!(kernel.axis_dims(ctx), Some(common::test::parse_dims(sizes)));
    assert!(kernel.is_elementwise(ctx), "a copy has no reductions");
}

/// One case per rule of the verifier.
#[rstest]
#[case::no_in_accesses(
    &[("ATTRS", "out_accesses: mkf.accesses [[d0, d1]]")],
    KernelErr::MissingAccesses { side: Boundary::Operand },
)]
#[case::operand_not_a_tensor(
    &[("OPERAND", "builtin.integer si64")],
    KernelErr::NotATensor { side: Boundary::Operand, index: 0 },
)]
#[case::map_count(
    &[("ATTRS", "in_accesses: mkf.accesses [], out_accesses: mkf.accesses OUT")],
    KernelErr::AccessCountMismatch { side: Boundary::Operand, accesses: 0, tensors: 1 },
)]
#[case::map_rank(
    &[("ATTRS", "in_accesses: mkf.accesses [[d0]], out_accesses: mkf.accesses OUT")],
    KernelErr::AccessRankMismatch {
        side: Boundary::Operand, index: 0, access_rank: 1, tensor_rank: 2,
    },
)]
#[case::axis_with_two_sizes(
    &[("OPERAND", "mkg.tensor <[B, 2048], f16, gpu:0>")],
    KernelErr::AxisSizeMismatch {
        side: Boundary::Result,
        index: 0,
        axis: AxisId::id(1),
        expected: Dim::Static(2048),
        got: Dim::Static(4096),
    },
)]
#[case::pinned_dimension_larger_than_one(
    &[("ATTRS", "in_accesses: mkf.accesses [[d0, 0]], out_accesses: mkf.accesses OUT")],
    KernelErr::PinnedZeroNotUnit {
        side: Boundary::Operand, index: 0, dim_index: 1, got: Dim::Static(4096),
    },
)]
#[case::axis_gap(
    &[("ATTRS", "in_accesses: mkf.accesses [[d0, d2]], out_accesses: mkf.accesses [[d0, d2]]")],
    KernelErr::AxisGap { axis: AxisId::id(1) },
)]
#[case::body_argument(&[("ARG", "mkf.field <{d0, d1}, f32>")], KernelErr::BodyArgsMismatch)]
#[case::no_yield(&[("BODY", "r = mkf.relu (a) : FIELD")], KernelErr::MissingYield)]
#[case::yielded_dtype(
    &[("BODY", "r = mkf.cast (a) : (FIELD) -> (mkf.field <{d0, d1}, f32>); mkf.yield (r)")],
    KernelErr::YieldTypesMismatch,
)]
#[case::tensor_in_body(
    &[("BODY", "r = mkg.relu (a) : TENSOR; mkf.yield (a)")],
    KernelErr::NonFieldBodyResult,
)]
#[case::unknown_axis_in_body(
    &[("BODY", "r = mkf.relu (a) : mkf.field <{d0, d2}, f16>; mkf.yield (a)")],
    KernelErr::AxisOutOfBounds { axis: AxisId::id(2), num_axes: 2 },
)]
fn verify_rejects(#[case] changes: &[(&str, &str)], #[case] expected: KernelErr) {
    let ctx = &mut Context::new();
    let kernel = relu_kernel(ctx, changes);
    assert_eq!(kernel_err(ctx, kernel), expected);
}

/// `y[b, n] = relu(x[ids[b], n])`. The capitalised words are placeholders.
const SELECT: &str = "
    mkg.graph @g: builtin.function <(X, IDS) -> (Y)> { ^entry(x: X, ids: IDS):
        y = mkf.kernel (x, ids) [in_accesses: mkf.accesses IN, out_accesses: mkf.accesses OUT]
            : (X, IDS) -> (Y) { ^body(a: mkf.field <{d0, d1}, f16>, i: mkf.field <{d0}, DT>):
            r = mkf.relu (a) : mkf.field <{d0, d1}, f16>;
            mkf.yield (r)
        };
        mkg.output (y)
    }";

fn select_graph(ctx: &mut Context, changes: &[(&str, &str)]) -> dialect_mkg::ops::GraphOp {
    let defaults = [
        ("X", "mkg.tensor <[32, 64], f16, gpu:0>"),
        ("IDS", "mkg.tensor <[B], DT, gpu:0>"),
        ("Y", "mkg.tensor <[B, 64], f16, gpu:0>"),
        ("DT", "si32"),
        ("IN", "[[in1, d1], [d0]]"),
        ("OUT", "[[d0, d1]]"),
    ];
    parse_graph(ctx, SELECT, &[changes, &defaults].concat())
}

/// Catches a gathered dimension that loses its operand in the text form, and one whose size is
/// taken for that of the axis that chooses the position.
#[test]
fn gathered_dimension_roundtrips() {
    let ctx = &mut Context::new();
    let graph = select_graph(ctx, &[]);
    let printed = graph.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
    let parsed = Operation::get_op::<dialect_mkg::ops::GraphOp>(parsed, ctx).expect("a graph");
    verify_graph(ctx, parsed);
    let kernel = kernels(ctx, parsed)[0];
    assert_eq!(
        kernel.axis_dims(ctx),
        Some(vec![Dim::sym("B"), Dim::Static(64)])
    );
    let expected = AccessEntry::Gathered { operand: 1 };
    assert_eq!(kernel.in_maps(ctx)[0].entries()[0], expected);
}

/// One case per thing that a gathered dimension must not do.
#[rstest]
#[case::missing_operand(&[("IN", "[[in2, d1], [d0]]")])]
#[case::positions_of_a_float_dtype(&[("IDS", "mkg.tensor <[B], f32, gpu:0>"), ("DT", "f32")])]
#[case::positions_at_computed_positions(&[("IN", "[[in1, d1], [in1]]")])]
#[case::written(&[("OUT", "[[in1, d1]]")])]
fn verify_rejects_gathered_dimension(#[case] changes: &[(&str, &str)]) {
    let ctx = &mut Context::new();
    let graph = select_graph(ctx, changes);
    let kernel = kernels(ctx, graph)[0];
    let err = kernel_err(ctx, kernel);
    assert!(
        matches!(err, KernelErr::IllegalIndexOperand { .. }),
        "{err}"
    );
}

/// The parser resolves names per kernel, so only a builder can make this mistake.
#[test]
fn verify_rejects_value_from_outside() {
    let ctx = &mut Context::new();
    let outer = parse_values(ctx, &["mkf.field <{d0, d1}, f16>"])[0];
    let kernel = relu_kernel(ctx, &[]);
    let relu = ReluOp::new(ctx, outer).expect_ok(ctx);
    relu.get_operation()
        .insert_at_front(kernel.get_body_block(ctx), ctx);
    assert!(matches!(
        kernel_err(ctx, kernel),
        KernelErr::UsesOuterValue { .. }
    ));
}

/// Guards `SingleDeviceInterface` in the op's interface list, which nothing else checks.
#[test]
fn verify_rejects_two_devices() {
    let ctx = &mut Context::new();
    let kernel = relu_kernel(ctx, &[("RESULT", "mkg.tensor <[B, 4096], f16, gpu:1>")]);
    assert!(kernel.get_operation().deref(ctx).verify(ctx).is_err());
}

#[test]
fn yield_outside_a_kernel_is_rejected() {
    let ctx = &mut Context::new();
    let field = parse_values(ctx, &["mkf.field <{d0}, f16>"])[0];
    let err = YieldOp::new(ctx, vec![field]).verify(ctx).unwrap_err();
    assert_eq!(
        err.err.downcast_ref::<KernelErr>(),
        Some(&KernelErr::YieldOutsideKernel)
    );
}

/// The builder's own checks: they catch what would otherwise panic or build a body with two
/// terminators.
#[test]
fn builder_rejects_missing_map_and_second_yield() {
    let ctx = &mut Context::new();
    let kernel = relu_kernel(ctx, &[]);
    let arg = kernel.get_body_block(ctx).deref(ctx).get_argument(0);
    let err = kernel.set_yield(ctx, vec![arg]).unwrap_err();
    assert_eq!(
        err.err.downcast_ref::<KernelErr>(),
        Some(&KernelErr::YieldAlreadySet)
    );

    let x = kernel.get_operation().deref(ctx).get_operand(0);
    let none = || AccessesAttr::new(vec![]);
    assert!(KernelOp::new(ctx, vec![x], vec![], none(), none()).is_err());
}
