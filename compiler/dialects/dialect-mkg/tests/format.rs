//! The textual form of the mkg ops must be enough to rebuild them.

use common::{DType, parse::parse_type};
use dialect_mkg::ops::{GraphOp, MatmulOp, OutputOp, ReluOp};
use pliron::{
    common_traits::Verify, context::Context, identifier::Identifier, op::Op, operation::Operation,
    parsable::parse_from_str, printable::Printable, result::ExpectOk,
};

/// Builds the 2-layer MLP `relu(x @ w1) @ w2` as an `mkg.graph`, prints it,
/// parses the text back, and checks that the parsed graph verifies and has
/// the same signature and op sequence.
#[test]
fn printed_graph_parses_back_and_verifies() {
    let ctx = &mut Context::new();
    let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
    let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

    let name = Identifier::try_from("mlp").expect("valid identifier");
    let graph = GraphOp::new(ctx, name, vec![x_ty, w_ty, w_ty]).expect_ok(ctx);
    let body = graph.get_entry_block(ctx);
    let [x, w1, w2] = [0, 1, 2].map(|i| body.deref(ctx).get_argument(i));

    let h = MatmulOp::new(ctx, x, w1, DType::F16).expect_ok(ctx);
    h.get_operation().insert_at_back(body, ctx);
    let a = ReluOp::new(ctx, h.get_result_res(ctx)).expect_ok(ctx);
    a.get_operation().insert_at_back(body, ctx);
    let y = MatmulOp::new(ctx, a.get_result_res(ctx), w2, DType::F16).expect_ok(ctx);
    y.get_operation().insert_at_back(body, ctx);
    graph
        .set_output(ctx, vec![y.get_result_res(ctx)])
        .expect_ok(ctx);
    // Anything the builders produce must also pass the verifier.
    graph.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

    let printed = graph.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
    parsed.deref(ctx).verify(ctx).expect_ok(ctx);

    let parsed = Operation::get_op::<GraphOp>(parsed, ctx).expect("an mkg.graph");
    assert_eq!(parsed.signature(ctx), graph.signature(ctx));
    let ops: Vec<_> = parsed.get_entry_block(ctx).iter(ctx).collect();
    assert_eq!(ops.len(), 4);
    assert!(Operation::get_op::<MatmulOp>(ops[0], ctx).is_some());
    assert!(Operation::get_op::<ReluOp>(ops[1], ctx).is_some());
    assert!(Operation::get_op::<MatmulOp>(ops[2], ctx).is_some());
    assert!(Operation::get_op::<OutputOp>(ops[3], ctx).is_some());
}
