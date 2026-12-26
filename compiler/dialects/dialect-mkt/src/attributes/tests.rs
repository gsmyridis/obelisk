use common::parse::parse_from_str;
use pliron::{attribute::AttrObj, printable::Printable, result::ExpectOk};
use rstest::rstest;

use super::*;

#[rstest]
#[case("mkt.bounds [cdiv(B, 128), 32]")]
#[case("mkt.bound 64")]
#[case("mkt.triggers [uniform(1), with_tail(2, 1)]")]
#[case("mkt.tile_offset [c0 * 128, 0]")]
#[case("mkt.event_coord [c0 / 1, c1 / 2, 0]")]
#[case("mkt.pad neg_inf")]
#[case("mkt.role_cfg <kind = consumer, warps = 8, regs = 232>")]
fn attributes_roundtrip(#[case] text: &str) {
    let ctx = &mut Context::new();
    let attr = parse_from_str::<AttrObj>(ctx, text).expect_ok(ctx);
    attr.verify(ctx).expect_ok(ctx);
    assert_eq!(attr.disp(ctx).to_string(), text);
}

#[rstest]
#[case::no_tasks("mkt.bounds [0]")]
#[case::negative_tile("mkt.bounds [cdiv(B, -1)]")]
#[case::no_steps("mkt.bound 0")]
#[case::event_fires_at_once("mkt.triggers [uniform(0)]")]
#[case::last_event_fires_at_once("mkt.triggers [with_tail(2, 0)]")]
#[case::tiles_on_top_of_each_other("mkt.tile_offset [c0 * 0]")]
#[case::division_by_zero("mkt.event_coord [c0 / 0]")]
#[case::no_warps("mkt.role_cfg <kind = loader, warps = 0, regs = 40>")]
#[case::no_registers("mkt.role_cfg <kind = storer, warps = 1, regs = 0>")]
#[case::no_rows("mkt.tile_size 0")]
fn verifier_rejects(#[case] text: &str) {
    let ctx = &mut Context::new();
    let attr = parse_from_str::<AttrObj>(ctx, text).expect_ok(ctx);
    assert!(attr.verify(ctx).is_err());
}

/// A number without a coordinate would otherwise be taken for `0`.
#[rstest]
#[case("mkt.tile_offset [128]")]
#[case("mkt.event_coord [1]")]
fn parser_rejects(#[case] text: &str) {
    let ctx = &mut Context::new();
    assert!(parse_from_str::<AttrObj>(ctx, text).is_err());
}
