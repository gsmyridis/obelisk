//! The structured ops and `mkg.transpose`: their text form and their operand checks.

use common::{AttentionConfig, test::parse_values};
use dialect_mkg::ops::{DecodeAttentionOp, GatherOp, GraphOp};
use pliron::{
    common_traits::Verify, context::Context, operation::Operation, parsable::parse_from_str,
    printable::Printable, result::ExpectOk,
};

const CONFIG: AttentionConfig = AttentionConfig::new(4, 2, 64, 0.125, 1e-6);

/// Types of the operands of a valid attention with [`CONFIG`].
const OPERANDS: [&str; 8] = [
    "mkg.tensor <[1, 512], bf16, gpu:0>",  // qkv
    "mkg.tensor <[16, 128], bf16, gpu:0>", // k_cache
    "mkg.tensor <[16, 128], bf16, gpu:0>", // v_cache
    "mkg.tensor <[16, 32], f32, gpu:0>",   // cos
    "mkg.tensor <[16, 32], f32, gpu:0>",   // sin
    "mkg.tensor <[1], si32, gpu:0>",       // pos
    "mkg.tensor <[64], bf16, gpu:0>",      // q_norm
    "mkg.tensor <[64], bf16, gpu:0>",      // k_norm
];

fn attention(
    ctx: &mut Context,
    types: &[&str],
    config: AttentionConfig,
) -> pliron::result::Result<DecodeAttentionOp> {
    let v = parse_values(ctx, types);
    let norm = (v.len() == 8).then(|| (v[6], v[7]));
    DecodeAttentionOp::new(ctx, v[0], v[1], v[2], v[3], v[4], v[5], norm, config)
}

/// Catches an op whose printed text does not parse, and an attention config that loses digits.
#[test]
fn decode_step_roundtrips() {
    let ctx = &mut Context::new();
    let [_, cache, _, rope, _, ids, norm, _] = OPERANDS;
    let types = [
        ("TABLE", "mkg.tensor <[256, 256], bf16, gpu:0>"),
        ("QKV_W", "mkg.tensor <[256, 512], bf16, gpu:0>"),
        ("QKV", OPERANDS[0]),
        ("CACHE", cache),
        ("ROPE", rope),
        ("IDS", ids),
        ("NORM", norm),
        ("ROW", "mkg.tensor <[1, 256], bf16, gpu:0>"),
    ];
    let config =
        "mkg.attn_config <heads = 4, kv_heads = 2, head_dim = 64, scale = 0.125, eps = 1e-6>";
    let text = "
        mkg.graph @decode: builtin.function
            <(TABLE, IDS, QKV_W, CACHE, CACHE, ROPE, ROPE, NORM, NORM) -> (IDS)> {
          ^entry(e: TABLE, t: IDS, w: QKV_W, k: CACHE, v: CACHE, c: ROPE, s: ROPE, qn: NORM, kn: NORM):
            x = mkg.gather (e, t) [] : (TABLE, IDS) -> (ROW);
            q = mkg.matmul (x, w) : (ROW, QKV_W) -> (QKV);
            a = mkg.decode_attention (q, k, v, c, s, t, qn, kn) [attn_config: CONFIG]
                : (QKV, CACHE, CACHE, ROPE, ROPE, IDS, NORM, NORM) -> (ROW);
            u = mkg.transpose (e) perm [1, 0] : (TABLE) -> (TABLE);
            l = mkg.matmul (a, u) : (ROW, TABLE) -> (ROW);
            y = mkg.argmax (l) [] : (ROW) -> (IDS);
            mkg.output (y)
        }"
    .replace("CONFIG", config);
    let text = types
        .iter()
        .fold(text, |text, (name, ty)| text.replace(name, ty));

    let mut parse = |text: &str| {
        let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
        op.deref(ctx).verify(ctx).expect_ok(ctx);
        let graph = Operation::get_op::<GraphOp>(op, ctx).expect("an mkg.graph");
        let configs: Vec<_> = graph
            .get_entry_block(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<DecodeAttentionOp>(op, ctx))
            .map(|attention| attention.config(ctx))
            .collect();
        assert_eq!(configs, [CONFIG]);
        op.disp(ctx).to_string()
    };
    let printed = parse(&text);
    parse(&printed);
}

#[test]
fn gather_needs_integer_indices() {
    let ctx = &mut Context::new();
    let v = parse_values(
        ctx,
        &[
            "mkg.tensor <[256, 64], bf16, gpu:0>",
            "mkg.tensor <[1], f32, gpu:0>",
        ],
    );
    assert!(GatherOp::new(ctx, v[0], v[1]).is_err());
}

/// The head counts must divide, and the row count of a cache must fit the batch: a cache without
/// a batch dimension is for one sequence only.
#[test]
fn attention_rejects_bad_heads_and_shared_cache() {
    let ctx = &mut Context::new();
    attention(ctx, &OPERANDS, CONFIG).expect_ok(ctx);
    let five_heads = AttentionConfig::new(5, 2, 64, 0.125, 1e-6);
    let mut wide = OPERANDS;
    wide[0] = "mkg.tensor <[1, 576], bf16, gpu:0>";
    assert!(attention(ctx, &wide, five_heads).is_err());

    let mut batch = OPERANDS;
    batch[0] = "mkg.tensor <[2, 512], bf16, gpu:0>";
    batch[5] = "mkg.tensor <[2], si32, gpu:0>";
    assert!(attention(ctx, &batch, CONFIG).is_err());
}

/// Catches an error that blames another operand than the one that is no tensor.
#[test]
fn attention_names_the_type_that_is_no_tensor() {
    let ctx = &mut Context::new();
    let mut types = OPERANDS;
    types[1] = "builtin.integer i1";
    let err = attention(ctx, &types, CONFIG).expect_err("a cache must be a tensor");
    let message = err.disp(ctx).to_string();
    assert!(message.contains("i1"), "{message}");
}

/// Text can have any number of operands. Verifying it must not panic.
#[test]
fn attention_with_too_few_operands_is_rejected() {
    let ctx = &mut Context::new();
    let text = "
        mkg.graph @g: builtin.function <(QKV) -> (ROW)> {
          ^entry(q: QKV):
            a = mkg.decode_attention (q) [attn_config: mkg.attn_config <heads = 4, kv_heads = 2, head_dim = 64, scale = 0.125, eps = 1e-6>]
                : (QKV) -> (ROW);
            mkg.output (a)
        }"
    .replace("QKV", OPERANDS[0])
    .replace("ROW", "mkg.tensor <[1, 256], bf16, gpu:0>");
    let op = parse_from_str(Operation::top_level_parser(), ctx, &text).expect_ok(ctx);
    assert!(op.deref(ctx).verify(ctx).is_err());
}
