use dialect_mkf::passes::{fuse_graph, lower_graph};
use dialect_mks::passes::schedule_graph;
use pliron::{printable::Printable, result::ExpectOk};
use rstest::rstest;

use super::*;
use crate::{
    lower_mks_to_mkt,
    passes::warp_specialize_graph,
    test_util::{TWO_LAYER, attention, cause, ops_of_kind, parse_mkt_graph, reparse},
    verify::GraphVerifyErr,
};

const CONFIG: SplitConfig = SplitConfig {
    num_sms: 132,
    max_split_k: 8,
    min_split_k_rows: 1,
    max_split_kv: 16,
    kv_tokens_at_once: 64,
    max_split_argmax: 64,
    min_argmax_cols: 2048,
};

/// Two products of 8 stream steps on a grid of 1 by 4, the first one with an epilogue.
fn small_batch_two_layer() -> String {
    TWO_LAYER
        .replace("cdiv(B, 128)", "1")
        .replace("[B, 512]", "[4, 512]")
}

/// Specializes and splits the graph in `text`.
fn split_text(ctx: &mut Context, text: &str, config: &SplitConfig) -> (GraphOp, IRStatus) {
    let graph = parse_mkt_graph(ctx, text);
    warp_specialize_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    let status = split_reductions(ctx, graph, config).expect_ok(ctx);
    (graph, status)
}

/// The name and the grid of each `mkt.tasks`.
fn families(ctx: &Context, graph: GraphOp) -> Vec<(String, Vec<BoundExpr>)> {
    let describe = |tasks: TasksOp| {
        let grid = tasks.grid(ctx);
        (tasks.get_symbol_name(ctx).to_string(), grid)
    };
    let all = ops_of_kind::<TasksOp>(ctx, graph);
    all.into_iter().map(describe).collect()
}

fn family(name: &str, grid: &[i64]) -> (String, Vec<BoundExpr>) {
    let grid = grid.iter().map(|&n| BoundExpr::Static(n)).collect();
    (name.to_string(), grid)
}

/// Catches a merge that comes before its parts, parts with a single step, and an op that prints
/// something that does not parse. Verification is part of the pass.
///
/// The second product waits for an Event in each step. Catches parts of it that go beyond the last one.
#[rstest]
// 33 SMs per Task, but with more than 4 parts one would have a single step.
#[case::evenly(8, [4, 4])]
// Three parts of the first product have 3 steps each, so 1 more than there are.
#[case::with_padding(3, [3, 2])]
fn splits_matrix_products(#[case] max_split_k: u32, #[case] parts: [i64; 2]) {
    let ctx = &mut Context::new();
    let config = SplitConfig {
        max_split_k,
        ..CONFIG
    };
    let (graph, _) = split_text(ctx, &small_batch_two_layer(), &config);
    let graph = reparse(ctx, graph);
    let expected = [
        family("first_parts", &[1, 4, parts[0]]),
        family("first_merge", &[1, 4]),
        family("second_parts", &[1, 4, parts[1]]),
        family("second_merge", &[1, 4]),
    ];
    assert_eq!(families(ctx, graph), expected);
}

/// Two products that share an input, a sum per row and a tile that the epilogue loads: the second
/// accumulator and the side load of the merge, which the graph above does not have.
#[test]
fn splits_a_product_with_row_sums_and_a_side_input() {
    let ctx = &mut Context::new();
    let (graph, _) = dialect_mkg::test::swiglu_fixture(ctx);
    let text = graph.get_operation().disp(ctx).to_string();
    let ctx = &mut Context::new();
    let op = pliron::parsable::parse_from_str(
        Operation::top_level_parser(),
        ctx,
        &text.replace("[B, ", "[4, "),
    )
    .expect_ok(ctx);
    let graph = Operation::get_op::<dialect_mkg::ops::GraphOp>(op, ctx).unwrap();
    lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    fuse_graph(ctx, graph).expect_ok(ctx);
    schedule_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    let graph = lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
    warp_specialize_graph(ctx, graph, &Default::default()).expect_ok(ctx);

    split_reductions(ctx, graph, &CONFIG).expect_ok(ctx);
    let graph = reparse(ctx, graph);
    let suffixes: Vec<bool> = families(ctx, graph)
        .iter()
        .map(|(name, _)| name.ends_with("_parts"))
        .collect();
    assert_eq!(suffixes, [true, false, true, false]);
}

/// The caches are updated by all parts, at positions that only the run knows. Catches a sliding
/// window that gets parts without tokens, or that the parts lose.
#[rstest]
#[case::all_tokens("", 16)]
#[case::sliding_window(", window = 128", 2)]
fn splits_attention(#[case] window: &str, #[case] parts: i64) {
    let ctx = &mut Context::new();
    let text = attention("").replace("eps = 1e-6", &format!("eps = 1e-6{window}"));
    let (graph, _) = split_text(ctx, &text, &CONFIG);
    let graph = reparse(ctx, graph);
    let printed = graph.get_operation().disp(ctx).to_string();
    // The config of the part and the one of the merge.
    assert_eq!(printed.matches(&format!("eps = 1e-6{window}>")).count(), 2);
    let expected = [
        family("attention_parts", &[1, 2, parts]),
        family("attention_merge", &[1, 2]),
    ];
    assert_eq!(families(ctx, graph), expected);
}

/// Catches a split that has no SMs to run on, one whose number of Tasks is a guess, and one of a
/// Task that has no template for its parts.
#[rstest]
#[case::no_idle_sms(small_batch_two_layer(), SplitConfig { num_sms: 7, ..CONFIG })]
#[case::fewer_sms_than_tasks(small_batch_two_layer(), SplitConfig { num_sms: 3, ..CONFIG })]
#[case::symbolic_grid(TWO_LAYER.to_string(), CONFIG)]
#[case::few_rows_per_task(small_batch_two_layer(), SplitConfig { min_split_k_rows: 129, ..CONFIG })]
fn leaves_a_graph_whole(#[case] text: String, #[case] config: SplitConfig) {
    let ctx = &mut Context::new();
    let (_, status) = split_text(ctx, &text, &config);
    assert_eq!(status, IRStatus::Unchanged);
}

// =======================================================================
// What the Verifier Sees in a Split Graph
// =======================================================================

/// The verifier's verdict on a split graph after `edit` changed its text. The printed names of
/// values are not stable, so an edit only relies on the syntax of the ops.
fn violation(text: &str, edit: impl Fn(&str) -> String) -> GraphVerifyErr {
    let ctx = &mut Context::new();
    let (graph, _) = split_text(ctx, text, &CONFIG);
    let text = graph.get_operation().disp(ctx).to_string();
    let edited = edit(&text);
    assert_ne!(text, edited, "the edit does not apply");
    let ctx = &mut Context::new();
    let graph = parse_mkt_graph(ctx, &edited);
    cause(verify_mkt_graph(ctx, graph).expect_err("the graph must be rejected"))
}

/// The merge would add partial results that are not there yet.
#[test]
fn rejects_a_merge_that_does_not_wait() {
    let ctx = &mut Context::new();
    let (graph, _) = split_text(ctx, &attention(""), &CONFIG);
    let [_, merge] = ops_of_kind::<TasksOp>(ctx, graph)[..] else {
        panic!("the attention is split in two");
    };
    let wait = merge.get_body_block(ctx).deref(ctx).get_head().unwrap();
    assert!(Operation::is_op::<EventWaitOp>(wait, ctx));
    Operation::erase(wait, ctx);
    let err: GraphVerifyErr =
        cause(verify_mkt_graph(ctx, graph).expect_err("the graph must be rejected"));
    assert_eq!(err, GraphVerifyErr::LoadNotCovered);
}

/// The Event would fire after some of the parts.
#[test]
fn rejects_an_event_that_does_not_count_all_parts() {
    let err = violation(&small_batch_two_layer(), |text| {
        text.replace("uniform(4)", "uniform(3)")
    });
    assert!(
        matches!(err, GraphVerifyErr::EventTriggerMismatch { .. }),
        "{err}"
    );
}

/// Two parts would run the same step, and nobody the last ones.
#[test]
fn rejects_parts_whose_steps_overlap() {
    let err = violation(&small_batch_two_layer(), |text| {
        text.replace("<steps = 2>", "<steps = 1>")
    });
    assert!(matches!(err, GraphVerifyErr::PartStepMismatch), "{err}");
}

/// Two parts would write the same partial result.
#[test]
fn rejects_a_grid_with_more_parts_than_partial_results() {
    let err = violation(&attention(""), |text| {
        let text = text.replace("<grid = [1, 2, 16]>", "<grid = [1, 2, 32]>");
        text.replace("uniform(16)", "uniform(32)")
    });
    assert!(matches!(err, GraphVerifyErr::StoreNotAPartition), "{err}");
}

/// Catches broken Split-Argmax verification/round-trip printing on wide vocabularies, or
/// over-splitting tiny vocabularies.
#[test]
fn splits_wide_argmax_and_leaves_narrow_unsplit() {
    let argmax_ir = |cols: i64| {
        format!(
            "mkt.graph @g <inputs = 1>
{{
  ^entry(logits: mkt.gbuffer <[1, {cols}], bf16, gpu:0>, out: mkt.gbuffer <[1], si32, gpu:0>):
    mkt.tasks @am (logits, out) <grid = [1]>
    {{
      ^body(r: mkt.coord , l_: mkt.gbuffer <[1, {cols}], bf16, gpu:0>, o_: mkt.gbuffer <[1], si32, gpu:0>):
        mkt.argmax_rows (l_, o_, r) <tile_m = 1>;
        mkt.yield ()
    }}
}}"
        )
    };

    let ctx = &mut Context::new();
    let (wide, status) = split_text(ctx, &argmax_ir(151_936), &CONFIG);
    assert_eq!(status, IRStatus::Changed);
    let wide = reparse(ctx, wide);
    assert_eq!(
        families(ctx, wide),
        [family("am_parts", &[1, 1, 64]), family("am_merge", &[1, 1])]
    );

    let ctx = &mut Context::new();
    let (narrow, status) = split_text(ctx, &argmax_ir(256), &CONFIG);
    assert_eq!(status, IRStatus::Unchanged);
    assert_eq!(families(ctx, narrow), [family("am", &[1])]);
}
