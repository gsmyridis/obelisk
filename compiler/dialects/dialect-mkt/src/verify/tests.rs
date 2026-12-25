//! One mutation per verifier branch, each a bug a pass could plausibly introduce.
//!
//! The fixture is a two-layer graph whose first Task is warp-specialized and whose
//! second is not, so both stages are covered.

use pliron::{
    combine::Parser,
    location::Source,
    parsable::{State, state_stream_from_iterator},
};
use rstest::rstest;

use super::*;

const TWO_LAYER: &str = include_str!("testdata/two_layer.mkt");

fn verify_text(text: &str) -> Result<()> {
    let ctx = &mut Context::new();
    let op = {
        let mut stream =
            state_stream_from_iterator(text.chars(), State::new(ctx, Source::InMemory));
        Operation::top_level_parser()
            .parse_stream(&mut stream)
            .into_result()
            .unwrap_or_else(|e| panic!("mutated fixture does not parse: {e:?}\n{text}"))
            .0
    };
    let graph = Operation::get_op::<GraphOp>(op, ctx).expect("fixture is an mkt.graph");
    verify_mkt_graph(ctx, graph)
}

/// Applies `(from, to)` edits; `from` must occur in the fixture.
fn mutate(edits: &[(&str, &str)]) -> String {
    let mut text = TWO_LAYER.to_string();
    for (from, to) in edits {
        assert!(text.contains(from), "edit does not apply: {from}");
        text = text.replace(from, to);
    }
    text
}

const LOAD_B: &str = "b0 = mkt.ch_acquire (lb)";
const NEXT_LOOP: &str = "mkt.yield ()
            };
            mkt.for () <bound = 8> : () -> ()
            {
              ^load_loop_b(kb: mkt.coord ):
                b0 = mkt.ch_acquire (lb)";

/// The consumer loop of a task whose A page feeds two MMAs and is read directly
/// while both run. `wait1` and `wait2` are the waits for the first and second MMA.
fn shared_page(wait1: &str, wait2: &str) -> String {
    const PA: &str = "mkt.page <[128, 64], f16>";
    const PB: &str = "mkt.page <[64, 128], f16>";
    const T: &str = "mkt.tile <[128, 128], f32>";
    let start = TWO_LAYER.find("                ma, mb, macc").unwrap();
    let end = TWO_LAYER.find("                mkt.yield (wacc)").unwrap();
    let mma = format!("({PA}, {PB}, {T}, mkt.token )");
    let expand = |s: &str| s.replace("PA", PA).replace("PB", PB).replace('T', T);
    let body = format!(
        "pc = mkt.ch_pop (cc) : {PB};
         ma, mb, macc, t1 = mkt.mma_async (pa, pb, acc) : {mma};
         ma2, mc, macc2, t2 = mkt.mma_async (ma, pc, acc) : {mma};
         ma3, xa = mkt.read_page (ma2) : ({PA}, mkt.tile <[128, 64], f16>);
         {};
         {};
         mkt.ch_release (ca, wa);
         mkt.ch_release (cb, wb);
         mkt.ch_release (cc, wc);
",
        expand(wait1),
        expand(wait2),
    );
    let rx = "cb: mkt.rx <4, [64, 128], f16>";
    let ch = "b_tx, b_rx = mkt.channel : (mkt.tx <4, [64, 128], f16>, mkt.rx <4, [64, 128], f16>);";
    let push = "mkt.ch_push_async (lb, b1, b_tok);";
    format!("{}{body}{}", &TWO_LAYER[..start], &TWO_LAYER[end..])
        .replacen(ch, &format!("{ch}\n{}", ch.replace("b_", "c_")), 1)
        .replacen("i, j, a_tx, b_tx)", "i, j, a_tx, b_tx, c_tx)", 1)
        .replacen("lb: mkt.tx <4, [64, 128], f16>", "lb: mkt.tx <4, [64, 128], f16>, lc: mkt.tx <4, [64, 128], f16>", 1)
        .replacen("(a_rx, b_rx, o_tx)", "(a_rx, b_rx, c_rx, o_tx)", 1)
        .replacen(rx, &format!("{rx}, {}", rx.replace("cb", "cc")), 1)
        .replacen(push, &format!(
            "{push}
             c0 = mkt.ch_acquire (lc) : {PB};
             c1, c_tok = mkt.load_async (lw, c0, k, lj) <offset = [c0 * 64, c1 * 128], pad = zero> : ({PB}, mkt.token );
             mkt.ch_push_async (lc, c1, c_tok);"
        ), 1)
}

const WAIT1: &str = "wb, wacc = mkt.wait (t1, mb, macc) : (mkt.token , PB, T) -> (PB, T)";
const WAIT2: &str =
    "wa, wc, wacc2 = mkt.wait (t2, ma3, mc, macc2) : (mkt.token , PA, PB, T) -> (PA, PB, T)";

#[test]
fn accepts_page_with_several_readers() {
    verify_text(&shared_page(WAIT1, WAIT2)).unwrap();
}

/// The first MMA is done, but the second one still reads the page.
#[test]
fn rejects_freeing_a_page_with_a_reader_left() {
    let text = shared_page(
        "wa, wb, wacc = mkt.wait (t1, ma3, mb, macc) : (mkt.token , PA, PB, T) -> (PA, PB, T)",
        "wc, wacc2 = mkt.wait (t2, mc, macc2) : (mkt.token , PB, T) -> (PB, T)",
    );
    let err = verify_text(&text).unwrap_err();
    assert!(
        matches!(
            err.err.downcast_ref::<MktVerifyErr>(),
            Some(MktVerifyErr::InvalidPageLifecycle { .. })
        ),
        "{err}"
    );
}

#[rstest]
#[case::as_written(&[])]
// Five column tiles signalled in pairs: the last Event fires after one Task, not two.
#[case::paired_event_with_tail(&[
    ("512]", "640]"),
    ("[512,", "[640,"),
    ("<bound = 8>", "<bound = 10>"),
    ("<grid = [cdiv(B, 128), 4]>", "<grid = [cdiv(B, 128), 5]>"),
    ("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[cdiv(B, 128), 3]>"),
    ("uniform(1), uniform(1)", "uniform(1), with_tail(2, 1)"),
    ("(sev, si, sj) <coord = [c0 / 1, c1 / 1]>", "(sev, si, sj) <coord = [c0 / 1, c1 / 2]>"),
    ("c1 / 2]>;\n            a =", "c1 / 4]>;\n            a ="),
])]
fn accepts(#[case] edits: &[(&str, &str)]) {
    verify_text(&mutate(edits)).unwrap();
}

#[rstest]
// ---- T1 ----
#[case::stage_a_op_next_to_roles(
    &[("a_tx, a_rx = mkt.channel", "z = mkt.tile_zero : mkt.tile <[128, 128], f32>;\n        a_tx, a_rx = mkt.channel")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::MixedTaskSpecialization)
)]
#[case::role_talks_to_itself(
    &[("(h_, i, j, ev_, o_rx)", "(h_, i, j, ev_, o_rx, c_tx, c_rx)"),
      ("so: mkt.rx <2, [128, 128], f16>", "so: mkt.rx <2, [128, 128], f16>, st: mkt.tx <2, [128, 128], f16>, sr: mkt.rx <2, [128, 128], f16>"),
      ("o_tx, o_rx = mkt.channel", "c_tx, c_rx = mkt.channel : (mkt.tx <2, [128, 128], f16>, mkt.rx <2, [128, 128], f16>);\n        o_tx, o_rx = mkt.channel")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::ChannelSelfLoop)
)]
// ---- T2 ----
#[case::page_never_pushed(
    &[(LOAD_B, "lost = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;\n                b0 = mkt.ch_acquire (lb)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LeakedLinearValue { .. })
)]
#[case::page_pushed_twice(
    &[("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);\n            mkt.ch_push (co, o1);")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::DoubleUsedLinearValue { .. })
)]
#[case::page_pushed_with_other_loads_token(
    &[("mkt.ch_push_async (la, a1, a_tok);", ""),
      ("mkt.ch_push_async (lb, b1, b_tok);", "mkt.ch_push_async (la, a1, b_tok);\n                mkt.ch_push_async (lb, b1, a_tok);")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
#[case::page_pushed_empty(
    &[("o1 = mkt.write_page (act, o0) : mkt.page <[128, 128], f16>;", ""), ("(co, o1)", "(co, o0)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
#[case::page_released_while_mma_reads_it(
    &[("wa, wb, wacc = mkt.wait (m_tok, ma, mb, macc) : (mkt.token , mkt.page <[128, 64], f16>, ", "wb, wacc = mkt.wait (m_tok, mb, macc) : (mkt.token , "),
      ("-> (mkt.page <[128, 64], f16>, mkt.page <[64, 128], f16>, mkt.tile", "-> (mkt.page <[64, 128], f16>, mkt.tile"),
      ("(ca, wa)", "(ca, ma)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
#[case::accumulator_read_while_mma_writes_it(
    &[("mkt.yield (wacc)", "mkt.yield (macc)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
#[case::page_acquired_once_but_used_every_iteration(
    &[("a0 = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;", ""),
      ("mkt.for () <bound = 8>", "a0 = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;\n            mkt.for () <bound = 8>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
#[case::pages_pushed_out_of_ring_order(
    &[("o0 = mkt.ch_acquire (co)", "older = mkt.ch_acquire (co) : mkt.page <[128, 128], f16>;\n            o0 = mkt.ch_acquire (co)"),
      ("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);\n            older1 = mkt.write_page (act, older) : mkt.page <[128, 128], f16>;\n            mkt.ch_push (co, older1);")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::InvalidPageLifecycle { .. })
)]
// ---- T3 ----
#[case::loader_fills_a_completely_before_b(
    &[(LOAD_B, NEXT_LOOP), ("(lw, b0, k, lj)", "(lw, b0, kb, lj)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::ChannelDeadlock { .. })
)]
#[case::loader_pushes_two_a_pages_per_step(
    &[(LOAD_B, "c0_ = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;
                c1_, c_tok = mkt.load_async (lx, c0_, li, k) <offset = [c0 * 128, c1 * 64], pad = zero> : (mkt.page <[128, 64], f16>, mkt.token );
                mkt.ch_push_async (la, c1_, c_tok);
                b0 = mkt.ch_acquire (lb)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::ChannelDeadlock { .. })
)]
#[case::output_page_nobody_pops(
    &[("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);
            extra = mkt.ch_acquire (co) : mkt.page <[128, 128], f16>;
            extra1 = mkt.write_page (act, extra) : mkt.page <[128, 128], f16>;
            mkt.ch_push (co, extra1);")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::ChannelNotDrained { .. })
)]
// ---- T4: writes ----
#[case::store_swaps_row_and_column(
    &[("(s0, sh, si, sj)", "(s0, sh, sj, si)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::StoreNotAPartition)
)]
#[case::both_tasks_write_y(
    &[("(x, w1, h, ev)", "(x, w1, y, ev)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::MultipleWriters)
)]
// ---- T4: Events ----
#[case::event_waits_for_too_many_tasks(
    &[("uniform(1), uniform(1)", "uniform(1), uniform(2)")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::EventTriggerMismatch { .. })
)]
#[case::event_declares_instances_nobody_signals(
    &[("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[cdiv(B, 128), 8]>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::EventBoundsMismatch)
)]
#[case::wait_polls_past_last_instance(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, k) <coord = [c0 / 1, c1 / 1]>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::WaitOutOfBounds)
)]
// ---- T4: ordering ----
#[case::signal_before_store_lands(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", ""),
      ("s2 = mkt.wait", "mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;\n            s2 = mkt.wait")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::SignalBeforeStoreComplete)
)]
#[case::signal_from_a_role_that_did_not_store(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", ""),
      ("(x_, w1_, i, j, a_tx, b_tx)", "(x_, w1_, i, j, a_tx, b_tx, ev_)"),
      ("lb: mkt.tx <4, [64, 128], f16>)", "lb: mkt.tx <4, [64, 128], f16>, lev: mkt.events <[cdiv(B, 128), 4]>)"),
      ("mkt.for () <bound = 8>", "mkt.event_signal (lev, li, lj) <coord = [c0 / 1, c1 / 1]>;\n            mkt.for () <bound = 8>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LoadNotCovered)
)]
#[case::load_without_wait(
    &[("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", "")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LoadNotCovered)
)]
#[case::wait_after_load(
    &[("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", ""),
      ("next = mkt.mma", "mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;\n            next = mkt.mma")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LoadNotCovered)
)]
#[case::wait_for_an_earlier_tile_than_the_load(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, k) <coord = [c0 / 1, c1 / 8]>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LoadNotCovered)
)]
#[case::wait_uses_another_coordinate(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, j) <coord = [c0 / 1, c1 / 1]>")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::LoadNotCovered)
)]
#[case::load_from_buffer_nobody_writes(
    &[("(h, ev, w2, y)", "(h2, ev, w2, y)"),
      ("h = mkt.alloca", "h2 = mkt.alloca : mkt.gbuffer <[B, 512], f16, gpu:0>;\n    h = mkt.alloca")],
    |e: &MktVerifyErr| matches!(e, MktVerifyErr::ReadOfUnwrittenBuffer)
)]
fn rejects(#[case] edits: &[(&str, &str)], #[case] expected: fn(&MktVerifyErr) -> bool) {
    let err = verify_text(&mutate(edits)).expect_err("mutation must be rejected");
    let kind = err
        .err
        .downcast_ref::<MktVerifyErr>()
        .unwrap_or_else(|| panic!("rejected by the wrong check: {err}"));
    assert!(expected(kind), "rejected for the wrong reason: {kind}");
}

/// Every SM runs families in program order, so a waiter placed before its producer
/// blocks all SMs even though the Event graph has no cycle.
#[test]
fn rejects_waiter_family_before_its_producer() {
    let first = TWO_LAYER.find("    mkt.tasks @first").unwrap();
    let second = TWO_LAYER.find("    mkt.tasks @second").unwrap();
    let end = TWO_LAYER.rfind("\n}").unwrap();
    let swapped = format!(
        "{}{};\n{}{}",
        &TWO_LAYER[..first],
        &TWO_LAYER[second..end],
        TWO_LAYER[first..second].trim_end().trim_end_matches(';'),
        &TWO_LAYER[end..],
    );
    let err = verify_text(&swapped).unwrap_err();
    assert!(
        matches!(
            err.err.downcast_ref::<MktVerifyErr>(),
            Some(MktVerifyErr::WaitBeforeProducer)
        ),
        "{err}"
    );
}

/// `Operation::verify` alone does not check dominance.
#[test]
fn rejects_use_before_definition() {
    let cast = "narrow = mkt.tile_cast (sum) : mkt.tile <[128, 128], f16>;";
    let relu = "act = mkt.tile_relu (narrow) : mkt.tile <[128, 128], f16>;";
    let text = mutate(&[(cast, ""), (relu, &format!("{relu}\n            {cast}"))]);
    assert!(verify_text(&text).is_err());
}
