use dialect_mkf::passes::{LowerOptions, lower_graph};
use pliron::{printable::Printable, result::ExpectOk};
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
/// busy, and 4-bit weights that are streamed in fewer steps than the group they are stored in,
/// because their tiles are taken for as large as those of `f16`.
#[rstest]
#[case::few_rows(8, [128, 512], 148, "x, w", "grid = [d0: 4, d1: 32], stream = [d2: 128]")]
#[case::several_tasks_per_sm(8, [128, 512], 3, "x, w", "grid = [d0: 4, d1: 240], stream = [d2: 32]")]
#[case::packed_right_operand(8, [128, 512], 3, "x, p", "grid = [d0: 4, d1: 240], stream = [d2: 128]")]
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
    let p = w.replace("f16", "mxfp4");
    let rhs = if operands == "x, p" { &p } else { &w };
    let text = format!(
        "mkg.graph @g: builtin.function <({x}, {w}, {p}) -> ({x}, {w})>
        {{
          ^entry(x: {x}, w: {w}, p: {p}):
            v = mkg.matmul (w, w) : ({w}, {w}) -> ({w});
            y = mkg.matmul ({operands}) : ({x}, {rhs}) -> ({x});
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
            shared_tile_n: None,
            max_tile_k: 128,
            max_rhs_bytes: 1 << 14,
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

/// Catches tiles that fill the rounds of Tasks only if a Task may span two rows. Each of these 16 rows
/// has a matrix of its own, so tiles of 176 columns would be 17 Tasks for each and 272 together:
/// two rounds on 132 SMs, and a third for the last 8. Only a target that computes rows with the same
/// 4-bit matrix together gets the narrow tiles for that.
#[rstest]
#[case::whole_rounds("f16", None, 192)]
#[case::not_packed("f16", Some(96), 192)]
#[case::shared("mxfp4", Some(96), 96)]
fn rows_with_their_own_weights(
    #[case] dtype: &str,
    #[case] shared_tile_n: Option<i64>,
    #[case] expected: i64,
) {
    let ctx = &mut Context::new();
    let tensor = |dims: &str, dtype: &str| format!("mkg.tensor <[{dims}], {dtype}, gpu:0>");
    let [x, y] = ["4, 4, 1024", "4, 4, 2880"].map(|dims| tensor(dims, "f16"));
    let [w, taken] = ["32, 1024, 2880", "4, 4, 1024, 2880"].map(|dims| tensor(dims, dtype));
    let ids = tensor("4, 4", "si32");
    let text = format!(
        "mkg.graph @g: builtin.function <({x}, {w}, {ids}) -> ({y})>
        {{
          ^entry(x: {x}, w: {w}, ids: {ids}):
            taken = mkg.take (w, ids) : ({w}, {ids}) -> ({taken});
            y = mkg.vecmat (x, taken) : ({x}, {taken}) -> ({y});
            mkg.output (y)
        }}"
    );
    let graph = parse_graph(ctx, &text);
    lower_graph(ctx, graph, &LowerOptions::default()).expect_ok(ctx);
    let config = ScheduleConfig {
        few_rows: Some(FewRowTiles {
            max_rows: 8,
            max_lhs_elems: 1 << 16,
            num_sms: 132,
            tile_n_step: 16,
            max_tile_n: 256,
            shared_tile_n,
            max_tile_k: 128,
            max_rhs_bytes: 1 << 15,
            max_steps_per_column: 256,
            max_lhs_elems_per_column: 1024,
        }),
        ..TASK_WAIT()
    };
    schedule_graph(ctx, graph, &config).expect_ok(ctx);
    let product = graph.get_entry_block(ctx).iter(ctx).next().unwrap();
    let built = op_schedule(ctx, product).expect("the product is scheduled");
    let tiles: Vec<_> = built.grid().iter().map(|axis| axis.tile_size).collect();
    assert_eq!(tiles, [1, 1, expected]);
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
