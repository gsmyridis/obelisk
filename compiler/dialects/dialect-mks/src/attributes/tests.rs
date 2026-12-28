use common::parse::parse_from_str;
use pliron::{attribute::AttrObj, printable::Printable, result::ExpectOk};
use rstest::rstest;

use super::*;
use crate::test_util::{cause, schedule};

const FULL: &str = "grid = [d0: 256, d1: 256], cluster = [d0: 2, d1: 1], stream = [d2: 64], \
                    wait = {in 0: stream_step, in 1: task}, reuse = {in 0: reload, in 2: retain}";

#[rstest]
#[case::no_stream_axes("grid = [d0: 128, d1: 128], stream = []")]
#[case::no_grid_axes("grid = [], stream = [d0: 64]")]
#[case::every_clause(FULL)]
fn schedule_roundtrips(#[case] clauses: &str) {
    let ctx = &mut Context::new();
    let attr = schedule(ctx, clauses);
    attr.verify(ctx).expect_ok(ctx);
    let printed = (Box::new(attr.clone()) as AttrObj).disp(ctx).to_string();
    let parsed = parse_from_str::<AttrObj>(ctx, &printed).expect_ok(ctx);
    assert_eq!(parsed.downcast_ref::<ScheduleAttr>(), Some(&attr));
}

/// Catches a clause that is parsed into the wrong field, which a round trip would not notice.
#[test]
fn clauses_may_come_in_any_order() {
    let reordered = "reuse = {in 2: retain, in 0: reload},
                     wait = {in 0: stream_step, in 1: task},
                     stream = [d2: 64],
                     cluster = [d0: 2, d1: 1],
                     grid = [d0: 256, d1: 256]";
    let [d0, d1, d2] = [0, 1, 2].map(AxisId::id);
    let expected = ScheduleAttr::new(
        vec![AxisTile::new(d0, 256), AxisTile::new(d1, 256)],
        vec![AxisTile::new(d2, 64)],
    )
    .with_cluster(vec![AxisCluster::new(d0, 2), AxisCluster::new(d1, 1)])
    .with_wait(0, WaitGranularity::StreamStep)
    .with_wait(1, WaitGranularity::Task)
    .with_reuse(0, ReusePolicy::Reload)
    .with_reuse(2, ReusePolicy::Retain);

    let ctx = &mut Context::new();
    assert_eq!(schedule(ctx, FULL), expected);
    assert_eq!(schedule(ctx, reordered), expected);
}

#[rstest]
#[case::missing_grid("stream = [d2: 64]")]
#[case::missing_stream("grid = [d0: 128]")]
#[case::repeated_clause("grid = [d0: 128], grid = [d1: 128], stream = []")]
#[case::unknown_clause("grid = [], stream = [], warps = [4]")]
#[case::unknown_keyword("grid = [], stream = [], wait = {in 0: warp}")]
#[case::operand_without_in("grid = [], stream = [], wait = {of 0: task}")]
#[case::repeated_operand("grid = [], stream = [], wait = {in 0: task, in 0: stream_step}")]
fn parser_rejects(#[case] clauses: &str) {
    let ctx = &mut Context::new();
    let text = format!("mks.schedule <{clauses}>");
    assert!(parse_from_str::<AttrObj>(ctx, &text).is_err());
}

#[rstest]
#[case(
    "grid = [d0: 0], stream = []",
    ScheduleAttrErr::NonPositiveTile { axis: AxisId::id(0), tile: 0 }
)]
#[case(
    "grid = [], stream = [d1: -16]",
    ScheduleAttrErr::NonPositiveTile { axis: AxisId::id(1), tile: -16 }
)]
#[case(
    "grid = [d0: 128, d0: 64], stream = []",
    ScheduleAttrErr::DuplicateAxis { axis: AxisId::id(0), clause: "grid" }
)]
#[case(
    "grid = [], stream = [d2: 64, d2: 32]",
    ScheduleAttrErr::DuplicateAxis { axis: AxisId::id(2), clause: "stream" }
)]
#[case(
    "grid = [d0: 128], stream = [d0: 64]",
    ScheduleAttrErr::AxisInBothGridAndStream { axis: AxisId::id(0) }
)]
#[case(
    "grid = [d0: 256], cluster = [d0: 0], stream = []",
    ScheduleAttrErr::NonPositiveClusterSize { axis: AxisId::id(0), size: 0 }
)]
#[case(
    "grid = [d0: 256], cluster = [d0: 2, d0: 2], stream = []",
    ScheduleAttrErr::DuplicateAxis { axis: AxisId::id(0), clause: "cluster" }
)]
#[case(
    "grid = [d0: 256], cluster = [d1: 2], stream = [d1: 64]",
    ScheduleAttrErr::ClusterAxisNotInGrid { axis: AxisId::id(1) }
)]
#[case(
    "grid = [d0: 128], cluster = [d0: 3], stream = []",
    ScheduleAttrErr::GridTileNotDivisibleByCluster {
        axis: AxisId::id(0), tile: 128, cluster_size: 3
    }
)]
fn verifier_rejects(#[case] clauses: &str, #[case] expected: ScheduleAttrErr) {
    let ctx = &mut Context::new();
    let err = schedule(ctx, clauses).verify(ctx).unwrap_err();
    assert_eq!(cause::<ScheduleAttrErr>(err), expected);
}
