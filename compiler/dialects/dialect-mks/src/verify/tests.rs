use pliron::result::ExpectOk;
use rstest::rstest;

use super::*;
use crate::{
    attributes::set_op_schedule,
    test_util::{
        Boundary, MATMUL_IN, MATMUL_OUT, cause, parse_graph, parse_kernel, schedule, two_matmuls,
    },
};

const MATMUL: &str = "
    acc = mkf.contract (in0, in1) reduce {d2} : mkf.field <{d0, d1}, f32>;
    f16 = mkf.cast (acc) : (mkf.field <{d0, d1}, f32>) -> (mkf.field <{d0, d1}, f16>);
    mkf.yield (f16)";

/// Verifies `kernel` with the given clauses, or without a schedule.
fn verify_with(ctx: &mut Context, kernel: KernelOp, clauses: &str) -> Result<()> {
    let schedule = schedule(ctx, clauses);
    set_op_schedule(ctx, kernel.get_operation(), schedule);
    verify_kernel_schedule(ctx, kernel)
}

#[rstest]
#[case::axis_missing(
    "grid = [d0: 128, d1: 128], stream = []",
    ScheduleVerifyErr::MissingAxis { axis: AxisId::id(2) }
)]
#[case::axis_unknown(
    "grid = [d0: 128, d1: 128], stream = [d2: 64, d3: 64]",
    ScheduleVerifyErr::AxisOutOfBounds { axis: AxisId::id(3), num_axes: 3 }
)]
#[case::tasks_share_a_sum(
    "grid = [d0: 128, d1: 128, d2: 64], stream = []",
    ScheduleVerifyErr::ReductionAxisInGrid { axis: AxisId::id(2) }
)]
#[case::wait_for_unknown_operand(
    "grid = [d0: 128, d1: 128], stream = [d2: 64], wait = {in 2: stream_step}",
    ScheduleVerifyErr::OperandIndexOutOfBounds {
        clause: "wait", operand_index: 2, num_inputs: 2
    }
)]
#[case::reuse_with_one_pass(
    "grid = [d0: 128, d1: 128], stream = [d2: 64], reuse = {in 0: reload}",
    ScheduleVerifyErr::ReuseRequiresMultiPass { operand_index: 0, pass_count: 1 }
)]
fn matmul_schedule_rejected(#[case] clauses: &str, #[case] expected: ScheduleVerifyErr) {
    let ctx = &mut Context::new();
    let kernel = parse_kernel(ctx, &MATMUL_IN, &[MATMUL_OUT], MATMUL);
    let err = verify_with(ctx, kernel, clauses).unwrap_err();
    assert_eq!(cause::<ScheduleVerifyErr>(err), expected);
}

#[test]
fn matmul_needs_a_schedule() {
    let ctx = &mut Context::new();
    let kernel = parse_kernel(ctx, &MATMUL_IN, &[MATMUL_OUT], MATMUL);
    let err = verify_kernel_schedule(ctx, kernel).unwrap_err();
    assert_eq!(
        cause::<ScheduleVerifyErr>(err),
        ScheduleVerifyErr::MissingSchedule
    );
    verify_with(ctx, kernel, "grid = [d0: 128, d1: 128], stream = [d2: 64]").expect_ok(ctx);
}

#[test]
fn empty_axis_rejected() {
    let ctx = &mut Context::new();
    let inputs = [("[B, 0], f16", "d0, d2"), ("[0, 4096], f16", "d2, d1")];
    let kernel = parse_kernel(ctx, &inputs, &[MATMUL_OUT], MATMUL);
    let clauses = "grid = [d0: 128, d1: 128], stream = [d2: 64]";
    assert_eq!(
        cause::<ScheduleVerifyErr>(verify_with(ctx, kernel, clauses).unwrap_err()),
        ScheduleVerifyErr::NonPositiveAxisExtent {
            axis: AxisId::id(2),
            extent: 0,
        }
    );
}

/// All Tasks along `d1` would write the same part of the second output.
#[test]
fn grid_axis_missing_from_one_output_rejected() {
    let ctx = &mut Context::new();
    let tensors = [("[B, 4096], f16", "d0, d1"), ("[B], f16", "d0")];
    let body = "a = mkf.relu (in0) : mkf.field <{d0, d1}, f16>;
                b = mkf.relu (in1) : mkf.field <{d0}, f16>;
                mkf.yield (a, b)";
    let kernel = parse_kernel(ctx, &tensors, &tensors, body);
    let err = verify_with(ctx, kernel, "grid = [d0: 128, d1: 128], stream = []").unwrap_err();
    assert_eq!(
        cause::<ScheduleVerifyErr>(err),
        ScheduleVerifyErr::GridAxisMissingFromOutput {
            axis: AxisId::id(1),
            output_index: 1,
        }
    );
}

/// `in0` is read by two passes over `d2`. Keeping it in SMEM needs a static size.
#[test]
fn retained_operand_needs_static_stream_axis() {
    let ctx = &mut Context::new();
    let inputs: [Boundary; 2] = [("[B, K], f16", "d0, d2"), ("[K, 4096], f16", "d2, d1")];
    let body = "ss = mkf.contract (in0, in0) reduce {d2} : mkf.field <{d0}, f16>;
                nx = mkf.mul (in0, ss) : mkf.field <{d0, d2}, f16>;
                acc = mkf.contract (nx, in1) reduce {d2} : mkf.field <{d0, d1}, f16>;
                mkf.yield (acc)";
    let kernel = parse_kernel(ctx, &inputs, &[MATMUL_OUT], body);
    let clauses = |policy| {
        format!("grid = [d0: 128, d1: 128], stream = [d2: 64], reuse = {{in 0: {policy}}}")
    };
    verify_with(ctx, kernel, &clauses("reload")).expect_ok(ctx);
    let err = verify_with(ctx, kernel, &clauses("retain")).unwrap_err();
    assert_eq!(
        cause::<ScheduleVerifyErr>(err),
        ScheduleVerifyErr::RetainRequiresStaticStreamAxis {
            operand_index: 0,
            axis: AxisId::id(2),
            symbol: "K".into(),
        }
    );
}

#[rstest]
#[case::graph_input_has_no_event(
    "grid = [d0: 128, d1: 128], stream = [d2: 64], wait = {in 1: stream_step}",
    "grid = [d0: 128, d1: 128], stream = [d2: 64]",
    ScheduleVerifyErr::StreamStepWaitOnUngatedOperand { operand_index: 1 }
)]
// Each producer Task writes whole rows, so there is nothing to wait for step by step.
#[case::producer_streams_the_same_axis(
    "grid = [d0: 128], stream = [d1: 128, d2: 64]",
    "grid = [d0: 128, d1: 128], stream = [d2: 64], wait = {in 0: stream_step}",
    ScheduleVerifyErr::StreamStepWaitWithoutMatchingProducerGrid { operand_index: 0 }
)]
fn stream_step_wait_rejected(
    #[case] first: &str,
    #[case] second: &str,
    #[case] expected: ScheduleVerifyErr,
) {
    let ctx = &mut Context::new();
    let graph = two_matmuls(ctx);
    let kernels: Vec<_> = graph.get_entry_block(ctx).iter(ctx).take(2).collect();
    for (kernel, clauses) in kernels.into_iter().zip([first, second]) {
        let schedule = schedule(ctx, clauses);
        set_op_schedule(ctx, kernel, schedule);
    }
    let err = verify_scheduled_graph(ctx, graph).unwrap_err();
    assert_eq!(cause::<ScheduleVerifyErr>(err), expected);
}

/// `mkg.gather` lets a schedule choose how many rows a Task gets, and nothing else.
#[rstest]
#[case::rows_per_task("grid = [d0: 2, d1: 16], stream = []", true)]
#[case::streams("grid = [d0: 2, d1: 16], stream = [d2: 4]", false)]
#[case::waits_per_step("grid = [d0: 2, d1: 16], stream = [], wait = {in 0: task}", false)]
#[case::keeps_a_page("grid = [d0: 2, d1: 16], stream = [], reuse = {in 0: retain}", false)]
#[case::splits_the_columns("grid = [d0: 2, d1: 8], stream = []", false)]
#[case::misses_a_dimension("grid = [d0: 2], stream = []", false)]
fn structured_op_schedule(#[case] clauses: &str, #[case] legal: bool) {
    let ctx = &mut Context::new();
    let graph = parse_graph(
        ctx,
        "mkg.graph @g: builtin.function <(mkg.tensor <[64, 16], f16, gpu:0>, mkg.tensor <[4], si32, gpu:0>) -> (mkg.tensor <[4, 16], f16, gpu:0>)>
        {
          ^entry(table: mkg.tensor <[64, 16], f16, gpu:0>, rows: mkg.tensor <[4], si32, gpu:0>):
            y = mkg.gather (table, rows) [] : (mkg.tensor <[64, 16], f16, gpu:0>, mkg.tensor <[4], si32, gpu:0>) -> (mkg.tensor <[4, 16], f16, gpu:0>);
            mkg.output (y)
        }",
    );
    let gather = graph.get_entry_block(ctx).iter(ctx).next().unwrap();
    let schedule = schedule(ctx, clauses);
    set_op_schedule(ctx, gather, schedule);
    match verify_scheduled_graph(ctx, graph) {
        Ok(_) => assert!(legal),
        Err(err) => {
            assert!(!legal, "{}", err.err);
            assert_eq!(
                cause::<ScheduleVerifyErr>(err),
                ScheduleVerifyErr::IllegalStructuredSchedule
            );
        }
    }
}
