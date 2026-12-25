//! The textual form of the mkg ops must be enough to rebuild them.

use common::{AttnConfig, DType, test::parse_type};
use dialect_mkg::ops::{
    ArgmaxOp, AttentionOp, GatherOp, GraphOp, MatmulOp, OutputOp, ReluOp, TransposeOp,
};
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
    assert!(Operation::is_op::<MatmulOp>(ops[0], ctx));
    assert!(Operation::is_op::<ReluOp>(ops[1], ctx));
    assert!(Operation::is_op::<MatmulOp>(ops[2], ctx));
    assert!(Operation::is_op::<OutputOp>(ops[3], ctx));
}

/// Round-trips `mkg.gather`, `mkg.attention` (with QK-norm), `mkg.transpose`,
/// and `mkg.argmax`, and checks that invalid head divisibility / index dtypes fail.
#[test]
fn qwen3_ops_roundtrip_and_reject_invalid_inputs() {
    let ctx = &mut Context::new();
    let table_ty = parse_type(ctx, "mkg.tensor <[256, 256], bf16, gpu:0>");
    let idx_ty = parse_type(ctx, "mkg.tensor <[1], si32, gpu:0>");
    let w_qkv_ty = parse_type(ctx, "mkg.tensor <[256, 512], bf16, gpu:0>");
    let kv_ty = parse_type(ctx, "mkg.tensor <[16, 128], bf16, gpu:0>");
    let rope_ty = parse_type(ctx, "mkg.tensor <[16, 32], f32, gpu:0>");
    let norm_ty = parse_type(ctx, "mkg.tensor <[64], bf16, gpu:0>");

    let g = GraphOp::new(
        ctx,
        Identifier::try_from("qwen3_ops").unwrap(),
        vec![
            table_ty, idx_ty, w_qkv_ty, kv_ty, kv_ty, rope_ty, rope_ty, idx_ty, norm_ty, norm_ty,
        ],
    )
    .expect_ok(ctx);
    let b = g.get_entry_block(ctx);
    let a: Vec<_> = b.deref(ctx).arguments().collect();

    // Invalid gather index dtype (float instead of integer).
    assert!(GatherOp::new(ctx, a[0], a[8]).is_err());
    // Invalid attention config (num_heads not divisible by num_kv_heads).
    let bad_cfg = AttnConfig::new(5, 2, 64, 0.125, 1e-6);
    assert!(AttentionOp::new(ctx, a[2], a[3], a[4], a[5], a[6], a[7], None, bad_cfg).is_err());

    let emb = GatherOp::new(ctx, a[0], a[1]).expect_ok(ctx);
    emb.get_operation().insert_at_back(b, ctx);
    let qkv = MatmulOp::new(ctx, emb.get_result_res(ctx), a[2], DType::BF16).expect_ok(ctx);
    qkv.get_operation().insert_at_back(b, ctx);
    let cfg = AttnConfig::new(4, 2, 64, 0.125, 1e-6);
    let attn = AttentionOp::new(
        ctx,
        qkv.get_result_res(ctx),
        a[3],
        a[4],
        a[5],
        a[6],
        a[7],
        Some((a[8], a[9])),
        cfg,
    )
    .expect_ok(ctx);
    attn.get_operation().insert_at_back(b, ctx);
    let w_t = TransposeOp::new(ctx, a[0], vec![1, 0]).expect_ok(ctx);
    w_t.get_operation().insert_at_back(b, ctx);
    let logits = MatmulOp::new(
        ctx,
        attn.get_result_res(ctx),
        w_t.get_result_res(ctx),
        DType::BF16,
    )
    .expect_ok(ctx);
    logits.get_operation().insert_at_back(b, ctx);
    let tok = ArgmaxOp::new(ctx, logits.get_result_res(ctx)).expect_ok(ctx);
    tok.get_operation().insert_at_back(b, ctx);
    g.set_output(ctx, vec![tok.get_result_res(ctx)])
        .expect_ok(ctx);
    g.get_operation().deref(ctx).verify(ctx).expect_ok(ctx);

    let printed = g.get_operation().disp(ctx).to_string();
    let parsed = parse_from_str(Operation::top_level_parser(), ctx, &printed).expect_ok(ctx);
    parsed.deref(ctx).verify(ctx).expect_ok(ctx);
}
