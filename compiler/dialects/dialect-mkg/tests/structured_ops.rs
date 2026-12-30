//! The structured ops, and the ops that attention is written with: their text form and their operand
//! checks.

use common::{AttentionConfig, DType, Dim, OptionalInputs, test::parse_values};
use dialect_mkg::{
    attributes::SliceAttr,
    ops::{
        AttentionOp, CacheAppendOp, DecodeAttentionOp, GatedDeltaOp, GatherOp, GraphOp, ReshapeOp,
        RmsNormOp, RopeOp, SliceOp,
    },
};
use pliron::{
    common_traits::Verify,
    context::Context,
    operation::Operation,
    parsable::{Parsable, parse_from_str},
    printable::Printable,
    result::ExpectOk,
};
use rstest::rstest;

const CONFIG: AttentionConfig =
    AttentionConfig::new(4, 2, 64, 0.125, 1e-6).with_sliding_window(Some(8));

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
    let (inputs, optional) = v.split_at(config.num_inputs());
    let optional = OptionalInputs::of(optional).expect("at most 3 optional inputs");
    let &[qkv, k_cache, v_cache, ref tables @ .., pos] = inputs else {
        panic!("at least 4 operands");
    };
    let tables = tables.first_chunk().copied();
    DecodeAttentionOp::new(ctx, qkv, k_cache, v_cache, tables, pos, optional, config)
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
    let config = "mkg.attn_config <heads = 4, kv_heads = 2, head_dim = 64, scale = 0.125, eps = 1e-6, window = 8>";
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

/// Without RoPE, the positions follow the caches. An op that kept the places of the others would read a gain
/// as positions.
#[test]
fn attention_without_rope_has_no_tables() {
    let ctx = &mut Context::new();
    let config = CONFIG.with_rotation(false);
    let [qkv, k_cache, v_cache, _, _, pos, q_norm, k_norm] = OPERANDS;
    let types = [qkv, k_cache, v_cache, pos, q_norm, k_norm];
    let op = attention(ctx, &types, config).expect_ok(ctx);
    let text = op.config(ctx).disp(ctx).to_string();
    let parsed: AttentionConfig =
        parse_from_str(AttentionConfig::parser(()), ctx, &text).expect_ok(ctx);
    assert_eq!(parsed, config);
    assert!(attention(ctx, &types, CONFIG).is_err());
}

/// The head counts must divide, and a cache per sequence must fit the batch. Without a batch
/// dimension, it is one that all rows belong to. Seven operands end with one sink per query head, and
/// not with half of the gains.
#[test]
fn attention_rejects_bad_heads_other_batch_and_missing_sinks() {
    let ctx = &mut Context::new();
    attention(ctx, &OPERANDS, CONFIG).expect_ok(ctx);
    let five_heads = AttentionConfig::new(5, 2, 64, 0.125, 1e-6);
    let mut wide = OPERANDS;
    wide[0] = "mkg.tensor <[1, 576], bf16, gpu:0>";
    assert!(attention(ctx, &wide, five_heads).is_err());

    let mut batch = OPERANDS;
    batch[0] = "mkg.tensor <[2, 512], bf16, gpu:0>";
    batch[5] = "mkg.tensor <[2], si32, gpu:0>";
    attention(ctx, &batch, CONFIG).expect_ok(ctx);
    for cache in &mut batch[1..3] {
        *cache = "mkg.tensor <[3, 16, 128], bf16, gpu:0>";
    }
    assert!(attention(ctx, &batch, CONFIG).is_err());

    let mut sinks = OPERANDS;
    assert!(attention(ctx, &sinks[..7], CONFIG).is_err());
    sinks[6] = "mkg.tensor <[4], bf16, gpu:0>";
    attention(ctx, &sinks[..7], CONFIG).expect_ok(ctx);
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

/// Catches an op of attention whose printed text does not parse.
#[test]
fn steps_of_attention_roundtrip() {
    let ctx = &mut Context::new();
    let types = [
        ("QKV", OPERANDS[0]),
        ("CACHE", OPERANDS[1]),
        ("ROPE", OPERANDS[3]),
        ("POS", OPERANDS[5]),
        ("HEADS", "mkg.tensor <[1, 2, 64], bf16, gpu:0>"),
        ("ROW", "mkg.tensor <[1, 128], bf16, gpu:0>"),
        ("SINKS", "mkg.tensor <[2], bf16, gpu:0>"),
        ("GAIN", OPERANDS[7]),
        ("WIDE", "mkg.tensor <[1, 2, 64], f32, gpu:0>"),
    ];
    let text = "
        mkg.graph @g: builtin.function <(QKV, CACHE, CACHE, ROPE, ROPE, POS, SINKS, GAIN) -> (ROW)> {
          ^entry(x: QKV, kc: CACHE, vc: CACHE, c: ROPE, s: ROPE, p: POS, n: SINKS, g: GAIN):
            f = mkg.slice (x) <dim = 1, start = 256, size = 128> : (QKV) -> (ROW);
            h = mkg.reshape (f) : (ROW) -> (HEADS);
            w = mkg.rms_norm (h, g) <eps = 0.25> : (HEADS, GAIN) -> (WIDE);
            r = mkg.rope (w, c, s, p) : (WIDE, ROPE, ROPE, POS) -> (HEADS);
            k = mkg.cache_append (kc, f, p) : (CACHE, ROW, POS) -> (CACHE);
            v = mkg.cache_append (vc, f, p) : (CACHE, ROW, POS) -> (CACHE);
            y = mkg.attention (r, k, v, p) <scale = 0.1> : (HEADS, CACHE, CACHE, POS) -> (ROW);
            z = mkg.attention (r, k, v, p, n) <scale = 0.1> sliding_window : 8
                : (HEADS, CACHE, CACHE, POS, SINKS) -> (ROW);
            mkg.output (z)
        }";
    let text = types
        .iter()
        .fold(text.to_string(), |text, (name, ty)| text.replace(name, ty));
    let mut print = |text: &str| {
        let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
        op.deref(ctx).verify(ctx).expect_ok(ctx);
        op.disp(ctx).to_string()
    };
    let printed = print(&text);
    for kept in ["start = 256", "eps = 0.25", "sliding_window : 8"] {
        assert!(printed.contains(kept), "{printed}");
    }
    print(&printed);
}

/// A slice may end at the end of its dimension and no later.
#[rstest]
#[case(384, 128, true)]
#[case(385, 128, false)]
#[case(-1, 128, false)]
#[case(0, 0, false)]
fn slices_stay_inside(#[case] start: i64, #[case] size: i64, #[case] legal: bool) {
    let ctx = &mut Context::new();
    let v = parse_values(ctx, &OPERANDS[..1]);
    let range = SliceAttr {
        dim: 1,
        start,
        size,
    };
    assert_eq!(SliceOp::new(ctx, v[0], range).is_ok(), legal);
}

/// Two symbols may differ at run time, so only the same ones prove an equal number of elements.
#[test]
fn reshape_keeps_symbols() {
    let ctx = &mut Context::new();
    let v = parse_values(ctx, &["mkg.tensor <[B, 512], bf16, gpu:0>"]);
    let heads = [Dim::Static(8), Dim::Static(64)];
    let mut with_rows = |rows: Dim| {
        let shape = [&[rows], &heads[..]].concat();
        ReshapeOp::new(ctx, v[0], shape).is_ok()
    };
    assert!(with_rows(Dim::sym("B")));
    assert!(!with_rows(Dim::sym("C")));
    assert!(!with_rows(Dim::ONE));
}

/// The passes that take a norm apart rely on each of these.
#[rstest]
#[case::fits("[B, 64], bf16", "[64], bf16", 1e-6, true)]
#[case::symbolic_size("[4, B], bf16", "[B], bf16", 1e-6, false)]
#[case::gain_per_row("[B, 64], bf16", "[B], bf16", 1e-6, false)]
#[case::integers("[B, 64], si32", "[64], bf16", 1e-6, false)]
#[case::no_epsilon("[B, 64], bf16", "[64], bf16", 0.0, false)]
fn rms_norm_checks_its_operands(
    #[case] x: &str,
    #[case] gain: &str,
    #[case] eps: f64,
    #[case] legal: bool,
) {
    let ctx = &mut Context::new();
    let types = [x, gain].map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    let v = parse_values(ctx, &types.each_ref().map(String::as_str));
    let norm = RmsNormOp::new(ctx, v[0], v[1], eps, DType::F32);
    assert_eq!(norm.is_ok(), legal);
}

/// Each case is one operand that does not fit the others.
#[rstest]
#[case::fits("[2, 4, 64], f32", "[16, 32], f32", "[2], si32", true)]
#[case::table_of_another_head_size("[2, 4, 64], f32", "[16, 64], f32", "[2], si32", false)]
#[case::rounded_table("[2, 4, 64], f32", "[16, 32], bf16", "[2], si32", false)]
#[case::positions_of_another_batch("[2, 4, 64], f32", "[16, 32], f32", "[1], si32", false)]
fn rope_checks_its_operands(
    #[case] x: &str,
    #[case] table: &str,
    #[case] pos: &str,
    #[case] legal: bool,
) {
    let ctx = &mut Context::new();
    let types = [x, table, table, pos].map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    let v = parse_values(ctx, &types.each_ref().map(String::as_str));
    let rope = RopeOp::new(ctx, v[0], v[1], v[2], v[3], DType::BF16);
    assert_eq!(rope.is_ok(), legal);
}

/// Each sequence of a cache has the same number of rows, and one without a batch dimension has them all.
#[rstest]
#[case::one_sequence("[16, 128], bf16", "[1, 128], bf16", "[1], si32", true)]
#[case::batch("[2, 16, 128], bf16", "[2, 128], bf16", "[2], si32", true)]
#[case::chunk("[16, 128], bf16", "[2, 128], bf16", "[2], si32", true)]
#[case::chunks("[2, 16, 128], bf16", "[6, 128], bf16", "[6], si32", true)]
#[case::uneven_chunks("[2, 16, 128], bf16", "[5, 128], bf16", "[5], si32", false)]
#[case::other_width("[16, 128], bf16", "[1, 64], bf16", "[1], si32", false)]
#[case::other_dtype("[16, 128], bf16", "[1, 128], f32", "[1], si32", false)]
fn cache_append_checks_its_operands(
    #[case] cache: &str,
    #[case] row: &str,
    #[case] pos: &str,
    #[case] legal: bool,
) {
    let ctx = &mut Context::new();
    let types = [cache, row, pos].map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    let v = parse_values(ctx, &types.each_ref().map(String::as_str));
    assert_eq!(CacheAppendOp::new(ctx, v[0], v[1], v[2]).is_ok(), legal);
}

/// The number of KV heads is not written down, so the widths must imply a legal one.
#[rstest]
#[case::two_kv_heads("[16, 128], bf16", 0.125, true)]
#[case::three_kv_heads_for_four("[16, 192], bf16", 0.125, false)]
#[case::half_a_head("[16, 32], bf16", 0.125, false)]
#[case::other_dtype("[16, 128], f32", 0.125, false)]
#[case::no_scale("[16, 128], bf16", 0.0, false)]
fn attention_checks_its_operands(#[case] cache: &str, #[case] scale: f64, #[case] legal: bool) {
    let ctx = &mut Context::new();
    let types = ["[1, 4, 64], bf16", cache, cache, "[1], si32"];
    let types = types.map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    let v = parse_values(ctx, &types.each_ref().map(String::as_str));
    let attention = AttentionOp::new(ctx, v[0], v[1], v[2], v[3], None, scale, None);
    assert_eq!(attention.is_ok(), legal);
}

/// The kernels index with sizes that they take from these types: here 2 heads of 64 elements that share a
/// query and a key of 32, so 192 mixed columns, and 4 numbers for the heads. A second update adds a key, 2
/// values and 2 numbers.
#[rstest]
#[case::batch("[4, 196]", "[192, 4]", "[4, 3, 192]", "[4, 2, 64, 32], f32", true)]
#[case::chunk("[4, 196]", "[192, 4]", "[3, 192]", "[2, 64, 32], f32", true)]
#[case::two_updates("[4, 358]", "[352, 4]", "[4, 3, 352]", "[4, 2, 64, 32], f32", true)]
#[case::half_an_update("[4, 278]", "[272, 4]", "[4, 3, 272]", "[4, 2, 64, 32], f32", false)]
#[case::other_batch("[4, 196]", "[192, 4]", "[4, 3, 192]", "[2, 2, 64, 32], f32", false)]
#[case::chunks("[4, 196]", "[192, 4]", "[2, 3, 192]", "[2, 2, 64, 32], f32", true)]
#[case::history_of_a_batch("[4, 196]", "[192, 4]", "[4, 3, 192]", "[2, 64, 32], f32", false)]
#[case::no_numbers("[4, 192]", "[192, 4]", "[4, 3, 192]", "[4, 2, 64, 32], f32", false)]
#[case::long_history("[4, 196]", "[192, 4]", "[4, 4, 192]", "[4, 2, 64, 32], f32", false)]
#[case::rounded_state("[4, 196]", "[192, 4]", "[4, 3, 192]", "[4, 2, 64, 32], bf16", false)]
fn gated_delta_checks_its_operands(
    #[case] projections: &str,
    #[case] conv: &str,
    #[case] history: &str,
    #[case] state: &str,
    #[case] legal: bool,
) {
    let ctx = &mut Context::new();
    let [projections, conv, history] = [projections, conv, history].map(|t| format!("{t}, bf16"));
    let types = [
        &projections,
        &conv,
        &history,
        state,
        "[2], bf16",
        "[2], bf16",
        "[4], si32",
    ];
    let types = types.map(|t| format!("mkg.tensor <{t}, gpu:0>"));
    let v = parse_values(ctx, &types.each_ref().map(String::as_str));
    let operands = v.try_into().expect("seven types");
    assert_eq!(GatedDeltaOp::new(ctx, operands, 1e-6).is_ok(), legal);
}
