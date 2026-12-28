use dialect_mkf::passes::{LowerMkgToMkf, LowerOptions, lower_graph};
use pliron::{pass::Passes, printable::Printable, result::ExpectOk};
use rstest::rstest;

use super::*;
use crate::{
    analysis::{DimTriggerCount, EventSpan},
    test_util::{cause, parse_graph, parse_kernel, schedule, two_matmuls},
};

const TASK_WAIT: fn() -> ScheduleConfig = || ScheduleConfig {
    enable_stream_step_wait: false,
    ..ScheduleConfig::default()
};

/// Schedules two products in a row and checks both schedules and the Events between them, also
/// after a round trip through text.
#[rstest]
#[case::stream_step_wait(
    ScheduleConfig::default(),
    "grid = [d0: 128, d1: 128], stream = [d2: 64]",
    "grid = [d0: 128, d1: 128], stream = [d2: 64], wait = {in 0: stream_step}",
    [(EventSpan::Tiled(128), 1), (EventSpan::Tiled(128), 1)],
)]
#[case::task_wait(
    TASK_WAIT(),
    "grid = [d0: 128, d1: 128], stream = [d2: 64]",
    "grid = [d0: 128, d1: 128], stream = [d2: 64]",
    [(EventSpan::Tiled(128), 1), (EventSpan::WholeDim, 32)],
)]
// Two SMs share a Task, but it still signals as one.
#[case::cluster(
    ScheduleConfig { tile_m: 256, tile_n: 256, cluster_m: 2, ..ScheduleConfig::default() },
    "grid = [d0: 256, d1: 256], cluster = [d0: 2], stream = [d2: 64]",
    "grid = [d0: 256, d1: 256], cluster = [d0: 2], stream = [d2: 64], wait = {in 0: stream_step}",
    [(EventSpan::Tiled(256), 1), (EventSpan::Tiled(256), 1)],
)]
fn schedules_two_matmuls(
    #[case] config: ScheduleConfig,
    #[case] first: &str,
    #[case] second: &str,
    #[case] events: [(EventSpan, u64); 2],
) {
    let ctx = &mut Context::new();
    let graph = two_matmuls(ctx);
    let status = schedule_graph(ctx, graph, &config).expect_ok(ctx);
    assert_eq!(status, IRStatus::Changed);

    let printed = graph.get_operation().disp(ctx).to_string();
    let graph = parse_graph(ctx, &printed);
    let kernels: Vec<_> = graph.get_entry_block(ctx).iter(ctx).take(2).collect();
    for (&kernel, clauses) in kernels.iter().zip([first, second]) {
        let expected = schedule(ctx, clauses);
        assert_eq!(op_schedule(ctx, kernel), Some(expected));
    }

    let plan = verify_scheduled_graph(ctx, graph).expect_ok(ctx);
    let [events_between] = plan.edges.as_slice() else {
        panic!("only the first product feeds the second");
    };
    assert_eq!(
        events_between.edge,
        GatedEdge {
            producer: kernels[0],
            producer_result_idx: 0,
            consumer: kernels[1],
            consumer_operand_idx: 0,
        }
    );
    let dims = events_between.dims.iter().map(|d| (d.span, d.trigger));
    let expected = events.map(|(span, count)| (span, DimTriggerCount::Uniform(count)));
    assert!(dims.eq(expected));

    let status = schedule_graph(ctx, graph, &config).expect_ok(ctx);
    assert_eq!(status, IRStatus::Unchanged);
}

/// Catches narrow tiles for a product that should not have them: one with too many rows for the
/// kernel, one whose tiles would be too long or need too much of the left operand for their width,
/// one whose right operand cannot be loaded before the wait, because the graph computes it, and one
/// with enough columns for wide tiles. Also catches a last round of Tasks that keeps only some SMs
/// busy.
#[rstest]
#[case::few_rows(8, [128, 512], 148, "x, w", "grid = [d0: 4, d1: 32], stream = [d2: 128]")]
#[case::several_tasks_per_sm(8, [128, 512], 3, "x, w", "grid = [d0: 4, d1: 240], stream = [d2: 32]")]
#[case::too_many_rows(3, [128, 512], 148, "x, w", "grid = [d0: 128, d1: 128], stream = [d2: 64]")]
#[case::too_many_steps(8, [127, 512], 148, "x, w", "grid = [d0: 128, d1: 128], stream = [d2: 64]")]
#[case::too_much_of_the_left_operand(8, [128, 511], 148, "x, w", "grid = [d0: 128, d1: 128], stream = [d2: 64]")]
#[case::computed_right_operand(8, [128, 512], 148, "x, v", "grid = [d0: 128, d1: 128], stream = [d2: 64]")]
#[case::many_columns(8, [128, 512], 2, "x, w", "grid = [d0: 128, d1: 192], stream = [d2: 64]")]
fn products_with_few_rows_get_narrow_tasks(
    #[case] max_rows: i64,
    #[case] max_per_column: [i64; 2],
    #[case] num_sms: i64,
    #[case] operands: &str,
    #[case] expected: &str,
) {
    let ctx = &mut Context::new();
    let [max_steps_per_column, max_lhs_elems_per_column] = max_per_column;
    let ty = |rows: i64| format!("mkg.tensor <[{rows}, 4096], f16, gpu:0>");
    let (x, w) = (ty(4), ty(4096));
    let text = format!(
        "mkg.graph @g: builtin.function <({x}, {w}) -> ({x}, {w})>
        {{
          ^entry(x: {x}, w: {w}):
            v = mkg.matmul (w, w) : ({w}, {w}) -> ({w});
            y = mkg.matmul ({operands}) : ({x}, {w}) -> ({x});
            mkg.output (y, v)
        }}"
    );
    let graph = parse_graph(ctx, &text);
    lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    let config = ScheduleConfig {
        many_cols: Some(ManyColumnTiles {
            min_cols: 1400 * num_sms,
            tile_n: 192,
        }),
        few_rows: Some(FewRowTiles {
            max_rows,
            max_lhs_elems: 1 << 16,
            num_sms,
            tile_n_step: 16,
            max_tile_n: 256,
            max_tile_k: 128,
            max_rhs_elems: 1 << 13,
            max_steps_per_column,
            max_lhs_elems_per_column,
        }),
        ..TASK_WAIT()
    };
    schedule_graph(ctx, graph, &config).expect_ok(ctx);
    let product = graph.get_entry_block(ctx).iter(ctx).nth(1).unwrap();
    let expected = schedule(ctx, expected);
    assert_eq!(op_schedule(ctx, product), Some(expected));
    verify_scheduled_graph(ctx, graph).expect_ok(ctx);
}

/// Splitting `d1` between Tasks would make them all write the second output.
#[test]
fn axis_missing_from_one_output_is_streamed() {
    let ctx = &mut Context::new();
    let tensors = [("[B, 4096], f16", "d0, d1"), ("[B], f16", "d0")];
    let body = "a = mkf.relu (in0) : mkf.field <{d0, d1}, f16>;
                b = mkf.relu (in1) : mkf.field <{d0}, f16>;
                mkf.yield (a, b)";
    let kernel = parse_kernel(ctx, &tensors, &tensors, body);
    let built = build_kernel_schedule(ctx, kernel, &ScheduleConfig::default()).expect_ok(ctx);
    let expected = schedule(ctx, "grid = [d0: 128], stream = [d1: 64]");
    assert_eq!(built, expected);
}

#[test]
fn rejects_unlowered_op_and_non_positive_tile() {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(mkg.tensor <[B, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>)>
        {
          ^entry(x: mkg.tensor <[B, 4096], f16, gpu:0>):
            y = mkg.relu (x) : mkg.tensor <[B, 4096], f16, gpu:0>;
            mkg.output (y)
        }",
    );
    let err = schedule_graph(ctx, graph, &ScheduleConfig::default()).unwrap_err();
    assert!(matches!(
        cause(err),
        ScheduleKernelsErr::UnloweredOpInGraph { .. }
    ));

    let config = ScheduleConfig {
        tile_k: 0,
        ..ScheduleConfig::default()
    };
    let err = schedule_graph(ctx, graph, &config).unwrap_err();
    assert_eq!(
        cause::<ScheduleKernelsErr>(err),
        ScheduleKernelsErr::NonPositiveConfigTile {
            field: "tile_k",
            value: 0,
        }
    );
}

/// A caller that tries one configuration after another must not start from an illegal graph.
#[test]
fn rejected_schedule_is_removed_again() {
    let ctx = &mut Context::new();
    // The second product reduces over the batch of the first one.
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>, mkg.tensor <[128, B], f16, gpu:0>) -> (mkg.tensor <[128, 4096], f16, gpu:0>)>
        {
          ^entry(x: mkg.tensor <[B, 4096], f16, gpu:0>, w: mkg.tensor <[4096, 4096], f16, gpu:0>, v: mkg.tensor <[128, B], f16, gpu:0>):
            h = mkg.matmul (x, w) : (mkg.tensor <[B, 4096], f16, gpu:0>, mkg.tensor <[4096, 4096], f16, gpu:0>) -> (mkg.tensor <[B, 4096], f16, gpu:0>);
            y = mkg.matmul (v, h) : (mkg.tensor <[128, B], f16, gpu:0>, mkg.tensor <[B, 4096], f16, gpu:0>) -> (mkg.tensor <[128, 4096], f16, gpu:0>);
            mkg.output (y)
        }",
    );
    let mut passes = Passes::default();
    passes.add_pass(LowerMkgToMkf::default());
    let analyses = &mut AnalysisManager::default();
    passes
        .run(graph.get_operation(), ctx, analyses)
        .expect_ok(ctx);

    // Waiting for all of `h` at once would need a trigger count that depends on `B`.
    schedule_graph(ctx, graph, &TASK_WAIT()).unwrap_err();
    let ops: Vec<_> = graph.get_entry_block(ctx).iter(ctx).collect();
    assert!(ops.iter().all(|&op| op_schedule(ctx, op).is_none()));
    schedule_graph(ctx, graph, &ScheduleConfig::default()).expect_ok(ctx);
}
