use pliron::result::ExpectOk;

use super::*;
use crate::{
    attributes::RoleKind,
    ops::{ForOp, LoadAsyncOp, RoleOp},
    test_util::{TWO_LAYER, cause, ops_of_kind, parse_mkt_graph, reparse},
    types::ChannelTxType,
};

#[test]
fn specializes_every_task_once() {
    let ctx = &mut Context::new();
    let graph = parse_mkt_graph(ctx, TWO_LAYER);
    let config = WarpSpecializeConfig::default();
    let status = warp_specialize_graph(ctx, graph, &config).expect_ok(ctx);
    assert_eq!(status, IRStatus::Changed);

    let graph = reparse(ctx, graph);
    let tasks = ops_of_kind::<TasksOp>(ctx, graph);
    assert_eq!(tasks.len(), 2);
    assert!(tasks.iter().all(|&t| is_task_warp_specialized(ctx, t)));

    let status = warp_specialize_graph(ctx, graph, &config).expect_ok(ctx);
    assert_eq!(status, IRStatus::Unchanged);
}

#[test]
fn rejects_a_zero_in_the_config() {
    let ctx = &mut Context::new();
    let graph = parse_mkt_graph(ctx, TWO_LAYER);
    let config = WarpSpecializeConfig {
        input_channel_depth: 0,
        ..WarpSpecializeConfig::default()
    };
    let err: WarpSpecializeErr = cause(warp_specialize_graph(ctx, graph, &config).unwrap_err());
    let field = "input_channel_depth";
    assert_eq!(err, WarpSpecializeErr::ZeroConfig { field });
}

/// The loop passes on the accumulator that it received, so the Task stores zeros. A consumer that
/// is written from a matrix product template would store the product.
#[test]
fn rejects_a_loop_that_drops_the_product() {
    let ctx = &mut Context::new();
    let text = TWO_LAYER.replace("mkt.yield (next)", "mkt.yield (acc)");
    let graph = parse_mkt_graph(ctx, &text);
    verify_mkt_graph(ctx, graph).expect("it is safe, but not a matrix product");

    let config = WarpSpecializeConfig::default();
    let err = cause(warp_specialize_graph(ctx, graph, &config).unwrap_err());
    assert!(matches!(
        err,
        WarpSpecializeErr::UnsupportedTaskShape { .. }
    ));
}

/// The first Task has two MMAs on one page, a sum over that same page and an input that is loaded
/// once.
#[test]
fn swiglu_fits_the_smem_budget() {
    let ctx = &mut Context::new();
    let (graph, _) = dialect_mkg::passes::swiglu_fixture(ctx);
    dialect_mkf::passes::lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    dialect_mkf::passes::fuse_graph(ctx, graph).expect_ok(ctx);
    dialect_mks::passes::schedule_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    let graph = crate::lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
    let config = WarpSpecializeConfig {
        smem_budget: Some(227 * 1024),
        ..WarpSpecializeConfig::default()
    };
    warp_specialize_graph(ctx, graph, &config).expect_ok(ctx);
    let graph = reparse(ctx, graph);

    let depths = |tasks: &TasksOp| -> Vec<u32> {
        let ops = tasks.get_body_block(ctx).deref(ctx).iter(ctx);
        ops.filter_map(|op| Operation::get_op::<ChannelOp>(op, ctx))
            .map(|ch| ChannelTxType::of_value(ctx, ch.get_result_tx(ctx)).unwrap())
            .map(|tx| tx.depth())
            .collect()
    };
    let depths: Vec<_> = ops_of_kind::<TasksOp>(ctx, graph)
        .iter()
        .map(depths)
        .collect();
    // Three 16 KB pages per step only fit three deep next to 64 KB of output.
    assert_eq!(depths, [vec![3, 3, 3, 2], vec![4, 4, 1, 2]]);
}

/// A side tile has one page, which the epilogue of a Task still uses while the loader may run ahead.
/// Catches a loader that waits for that page before it fills the stream channels.
#[test]
fn loads_side_tiles_after_the_stream() {
    let ctx = &mut Context::new();
    let (graph, _) = dialect_mkg::passes::swiglu_fixture(ctx);
    dialect_mkf::passes::lower_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    dialect_mkf::passes::fuse_graph(ctx, graph).expect_ok(ctx);
    dialect_mks::passes::schedule_graph(ctx, graph, &Default::default()).expect_ok(ctx);
    let graph = crate::lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
    warp_specialize_graph(ctx, graph, &Default::default()).expect_ok(ctx);

    let mut side_loads = 0;
    for tasks in ops_of_kind::<TasksOp>(ctx, graph) {
        let ops = tasks.get_body_block(ctx).deref(ctx).iter(ctx);
        let loader = ops
            .filter_map(|op| Operation::get_op::<RoleOp>(op, ctx))
            .find(|role| role.get_attr_cfg(ctx).unwrap().kind() == RoleKind::Loader)
            .expect("every Task has a loader");
        let mut stream_done = false;
        for op in loader.get_entry_block(ctx).deref(ctx).iter(ctx) {
            stream_done |= Operation::is_op::<ForOp>(op, ctx);
            if Operation::is_op::<LoadAsyncOp>(op, ctx) {
                assert!(stream_done);
                side_loads += 1;
            }
        }
    }
    assert!(side_loads > 0, "the fixture has a side input");
}
