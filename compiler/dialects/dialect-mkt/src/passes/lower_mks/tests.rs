use dialect_mks::{
    DimTriggerCount::{self, Uniform},
    ScheduleConfig,
};
use pliron::{location::Location, result::ExpectOk};
use rstest::rstest;

use super::*;
use crate::{
    ops::{LoadTileOp, TasksOp},
    passes::warp_specialize_graph,
    test_util::{cause, ops_of_kind, parse_scheduled, reparse, scheduled_matmuls},
    verify::is_task_warp_specialized,
};

/// One wait per stream step needs one Event per tile of the shared axis. One wait per Task needs a
/// single Event that counts all of them.
#[rstest]
#[case::stream_step(true, [Uniform(1), Uniform(1)], "[cdiv(B, 128), 32]")]
#[case::task(false, [Uniform(1), Uniform(32)], "[cdiv(B, 128), 1]")]
fn lowers_two_matmuls(
    #[case] enable_stream_step_wait: bool,
    #[case] triggers: [DimTriggerCount; 2],
    #[case] event_grid: &str,
) {
    let ctx = &mut Context::new();
    let config = ScheduleConfig {
        enable_stream_step_wait,
        ..ScheduleConfig::default()
    };
    let scheduled = scheduled_matmuls(ctx, 2, &["y1"], &config);
    let lowered = lower_mks_to_mkt(ctx, scheduled).expect_ok(ctx);
    let graph = reparse(ctx, lowered);

    assert_eq!(ops_of_kind::<AllocBufferOp>(ctx, graph).len(), 1);
    let tasks = ops_of_kind::<TasksOp>(ctx, graph);
    assert_eq!(tasks.len(), 2);
    assert!(tasks.iter().all(|&t| !is_task_warp_specialized(ctx, t)));

    let [events] = ops_of_kind::<EventsOp>(ctx, graph)[..] else {
        panic!("one edge needs one mkt.events");
    };
    assert_eq!(events.get_attr_triggers(ctx).unwrap().triggers(), triggers);
    let events_ty = EventsType::of_value(ctx, events.get_result_events(ctx)).unwrap();
    let bounds: Vec<String> = events_ty.bounds().iter().map(|b| b.to_string()).collect();
    assert_eq!(format!("[{}]", bounds.join(", ")), event_grid);
}

/// A tile that nothing reads would still cost its share of the bandwidth.
#[test]
fn flat_kernel_loads_only_what_it_uses() {
    let ctx = &mut Context::new();
    let ty = "mkg.tensor <[B, 512], f16, gpu:0>";
    let field = "mkf.field <{d0, d1}, f16>";
    let text = format!(
        "mkg.graph @g: builtin.function <({ty}, {ty}) -> ({ty})>
        {{
          ^entry(used: {ty}, unused: {ty}):
            y = mkf.kernel (used, unused) [in_accesses: mkf.accesses [[d0, d1], [d0, d1]], out_accesses: mkf.accesses [[d0, d1]]] : ({ty}, {ty}) -> ({ty})
            {{
              ^body(a: {field}, b: {field}):
                r = mkf.relu (a) : {field};
                mkf.yield (r)
            }};
            mkg.output (y)
        }}"
    );
    let scheduled = parse_scheduled(ctx, &text, &ScheduleConfig::default());
    let graph = lower_mks_to_mkt(ctx, scheduled).expect_ok(ctx);
    let [tasks] = ops_of_kind::<TasksOp>(ctx, graph)[..] else {
        panic!("one kernel becomes one mkt.tasks");
    };
    let body = tasks.get_body_block(ctx).deref(ctx);
    let loads = body
        .iter(ctx)
        .filter(|&op| Operation::is_op::<LoadTileOp>(op, ctx));
    assert_eq!(loads.count(), 1);
}

/// If one tensor had two buffers, only one would be written, and the caller would read garbage from
/// the other.
#[rstest]
#[case::repeated_output(["y0", "y0"])]
#[case::input_as_output(["y0", "x"])]
fn rejects_aliased_outputs(#[case] outputs: [&str; 2]) {
    let ctx = &mut Context::new();
    let graph = scheduled_matmuls(ctx, 1, &outputs, &ScheduleConfig::default());
    let err: LowerMksErr = cause(lower_mks_to_mkt(ctx, graph).unwrap_err());
    assert_eq!(err, LowerMksErr::AliasedOutput { index: 1 });
}

/// Catches a pass that drops the location of a kernel: an error about its Tasks could not say which
/// line of the model it comes from.
#[test]
fn tasks_have_the_location_of_their_kernel() {
    let ctx = &mut Context::new();
    let scheduled = scheduled_matmuls(ctx, 1, &["y0"], &ScheduleConfig::default());
    let loc = Location::Named {
        name: "layer".to_string(),
        child_loc: Box::new(Location::Unknown),
    };
    let ops: Vec<_> = scheduled.get_entry_block(ctx).iter(ctx).collect();
    for op in ops.into_iter().filter(|&op| is_schedulable_op(ctx, op)) {
        op.deref_mut(ctx).set_loc(loc.clone());
    }

    let graph = lower_mks_to_mkt(ctx, scheduled).expect_ok(ctx);
    warp_specialize_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    let tasks = ops_of_kind::<TasksOp>(ctx, graph);
    assert!(!tasks.is_empty() && tasks.iter().all(|t| t.loc(ctx) == loc));
}
