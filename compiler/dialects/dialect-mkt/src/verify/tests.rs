//! One mutation per branch of the verifier, each a bug that a pass could plausibly introduce.
//!
//! The Tasks of the first layer in the fixture are in Stage B and those of the second in Stage A.

use common::DType;
use rstest::rstest;

use super::*;
use crate::{
    ops::{AttentionOpErr, GatherRowsErr},
    test_util::{TWO_LAYER, attention, cause, parse_mkt_graph},
};

fn verify_text(text: &str) -> Result<()> {
    let ctx = &mut Context::new();
    let graph = parse_mkt_graph(ctx, text);
    verify_mkt_graph(ctx, graph)
}

/// The rule that `text` breaks.
fn violation(text: &str) -> GraphVerifyErr {
    cause(verify_text(text).expect_err("the graph must be rejected"))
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

/// The fixture with a consumer whose A page goes into two MMAs and is read directly while both
/// run. `wait1` and `wait2` are the waits for the first and second MMA.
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
    let err = violation(&text);
    assert!(
        matches!(err, GraphVerifyErr::InvalidPageLifecycle { .. }),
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
// One Event per row of tiles, signalled by all four Tasks of the row.
#[case::event_per_row(&[
      ("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[cdiv(B, 128), 1]>"),
      ("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "mkt.event_signal (sev, si) <coord = [c0 / 1, 0]>;"),
      ("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", "mkt.event_wait (ev_, i) <coord = [c0 / 1, 0]>;"),
      ("uniform(1), uniform(1)", "uniform(1), uniform(4)"),
])]
fn accepts(#[case] edits: &[(&str, &str)]) {
    verify_text(&mutate(edits)).unwrap();
}

/// `expected` is the variant of [`GraphVerifyErr`].
#[rstest]
// ---- T1 ----
#[case::stage_a_op_next_to_roles(
    &[("a_tx, a_rx = mkt.channel", "z = mkt.tile_zero : mkt.tile <[128, 128], f32>;\n        a_tx, a_rx = mkt.channel")],
    "MixedTaskSpecialization"
)]
#[case::role_talks_to_itself(
    &[("(h_, i, j, ev_, o_rx)", "(h_, i, j, ev_, o_rx, c_tx, c_rx)"),
      ("so: mkt.rx <2, [128, 128], f16>", "so: mkt.rx <2, [128, 128], f16>, st: mkt.tx <2, [128, 128], f16>, sr: mkt.rx <2, [128, 128], f16>"),
      ("o_tx, o_rx = mkt.channel", "c_tx, c_rx = mkt.channel : (mkt.tx <2, [128, 128], f16>, mkt.rx <2, [128, 128], f16>);\n        o_tx, o_rx = mkt.channel")],
    "ChannelSelfLoop"
)]
#[case::two_roles_pop_from_one_channel(
    &[("(h_, i, j, ev_, o_rx)", "(h_, i, j, ev_, o_rx, a_rx)"),
      ("so: mkt.rx <2, [128, 128], f16>", "so: mkt.rx <2, [128, 128], f16>, sa: mkt.rx <4, [128, 64], f16>")],
    "ChannelEndpointNotExclusive"
)]
// ---- T2 ----
#[case::page_never_pushed(
    &[(LOAD_B, "lost = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;\n                b0 = mkt.ch_acquire (lb)")],
    "LeakedLinearValue"
)]
#[case::page_pushed_twice(
    &[("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);\n            mkt.ch_push (co, o1);")],
    "DoubleUsedLinearValue"
)]
#[case::page_pushed_with_other_loads_token(
    &[("mkt.ch_push_async (la, a1, a_tok);", ""),
      ("mkt.ch_push_async (lb, b1, b_tok);", "mkt.ch_push_async (la, a1, b_tok);\n                mkt.ch_push_async (lb, b1, a_tok);")],
    "InvalidPageLifecycle"
)]
#[case::page_pushed_empty(
    &[("o1 = mkt.write_page (act, o0) : mkt.page <[128, 128], f16>;", ""), ("(co, o1)", "(co, o0)")],
    "InvalidPageLifecycle"
)]
#[case::page_released_while_mma_reads_it(
    &[("wa, wb, wacc = mkt.wait (m_tok, ma, mb, macc) : (mkt.token , mkt.page <[128, 64], f16>, ", "wb, wacc = mkt.wait (m_tok, mb, macc) : (mkt.token , "),
      ("-> (mkt.page <[128, 64], f16>, mkt.page <[64, 128], f16>, mkt.tile", "-> (mkt.page <[64, 128], f16>, mkt.tile"),
      ("(ca, wa)", "(ca, ma)")],
    "InvalidPageLifecycle"
)]
#[case::accumulator_read_while_mma_writes_it(
    &[("mkt.yield (wacc)", "mkt.yield (macc)")],
    "InvalidPageLifecycle"
)]
#[case::page_acquired_once_but_used_every_iteration(
    &[("a0 = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;", ""),
      ("mkt.for () <bound = 8>", "a0 = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;\n            mkt.for () <bound = 8>")],
    "InvalidPageLifecycle"
)]
#[case::pages_pushed_out_of_ring_order(
    &[("o0 = mkt.ch_acquire (co)", "older = mkt.ch_acquire (co) : mkt.page <[128, 128], f16>;\n            o0 = mkt.ch_acquire (co)"),
      ("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);\n            older1 = mkt.write_page (act, older) : mkt.page <[128, 128], f16>;\n            mkt.ch_push (co, older1);")],
    "InvalidPageLifecycle"
)]
// ---- T3 ----
#[case::loader_fills_a_completely_before_b(
    &[(LOAD_B, NEXT_LOOP), ("(lw, b0, k, lj)", "(lw, b0, kb, lj)")],
    "ChannelDeadlock"
)]
#[case::loader_pushes_two_a_pages_per_step(
    &[(LOAD_B, "c0_ = mkt.ch_acquire (la) : mkt.page <[128, 64], f16>;
                c1_, c_tok = mkt.load_async (lx, c0_, li, k) <offset = [c0 * 128, c1 * 64], pad = zero> : (mkt.page <[128, 64], f16>, mkt.token );
                mkt.ch_push_async (la, c1_, c_tok);
                b0 = mkt.ch_acquire (lb)")],
    "ChannelDeadlock"
)]
#[case::output_page_nobody_pops(
    &[("mkt.ch_push (co, o1);", "mkt.ch_push (co, o1);
            extra = mkt.ch_acquire (co) : mkt.page <[128, 128], f16>;
            extra1 = mkt.write_page (act, extra) : mkt.page <[128, 128], f16>;
            mkt.ch_push (co, extra1);")],
    "ChannelNotDrained"
)]
// ---- T4: writes ----
#[case::store_swaps_row_and_column(
    &[("(s0, sh, si, sj)", "(s0, sh, sj, si)")],
    "StoreNotAPartition"
)]
#[case::store_to_an_input(
    &[("(x, w1, h, ev)", "(w3, w1, x, ev)"),
      ("w2: mkt.gbuffer <[512, 512], f16, gpu:0>, y:", "w2: mkt.gbuffer <[512, 512], f16, gpu:0>, w3: mkt.gbuffer <[B, 512], f16, gpu:0>, y:"),
      ("<inputs = 3>", "<inputs = 4>")],
    "StoreToInput"
)]
#[case::output_nobody_writes(
    &[("y: mkt.gbuffer <[B, 512], f16, gpu:0>):", "y: mkt.gbuffer <[B, 512], f16, gpu:0>, z: mkt.gbuffer <[B, 512], f16, gpu:0>):")],
    "UnwrittenOutput"
)]
#[case::both_tasks_write_y(
    &[("(x, w1, h, ev)", "(x, w1, y, ev)")],
    "MultipleWriters"
)]
#[case::tasks_that_differ_only_in_an_unused_coordinate(
    &[("mkt.tasks @second (h, ev, w2, y) <grid = [cdiv(B, 128), 4]>", "mkt.tasks @second (h, ev, w2, y) <grid = [cdiv(B, 128), 4, 2]>"),
      ("^second(i: mkt.coord , j: mkt.coord ,", "^second(i: mkt.coord , j: mkt.coord , unused: mkt.coord ,")],
    "StoreNotAPartition"
)]
#[case::store_in_every_stream_step(
    &[("mkt.yield (next)", "part = mkt.tile_cast (next) : mkt.tile <[128, 128], f16>;
            mkt.store_tile (part, y_, i, j) <offset = [c0 * 128, c1 * 128]>;
            mkt.yield (next)"),
      ("        mkt.store_tile (out, y_, i, j) <offset = [c0 * 128, c1 * 128]>;\n        mkt.yield ()", "        mkt.yield ()")],
    "RepeatedHbmWrite"
)]
#[case::task_reads_what_it_writes(
    &[("mkt.load_tile (w2_, k, j)", "mkt.load_tile (y_, k, j)")],
    "TaskReadsOwnOutput"
)]
// ---- T4: Events ----
#[case::event_nobody_signals(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "")],
    "EventWithoutSignaler"
)]
#[case::event_signalled_twice(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;\n            mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;")],
    "MultipleSignalers"
)]
// With an odd number of rows, the last Event would get one signal, not two.
#[case::rows_of_a_symbolic_batch_signalled_in_pairs(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "mkt.event_signal (sev, si, sj) <coord = [c0 / 2, c1 / 1]>;")],
    "SymbolicNonUnitTrigger"
)]
#[case::event_counts_every_row_of_a_symbolic_batch(
    &[("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[1, 4]>"),
      ("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "mkt.event_signal (sev, sj) <coord = [0, c0 / 1]>;"),
      ("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", "mkt.event_wait (ev_, k) <coord = [0, c0 / 2]>;")],
    "SymbolicUnreferencedGridDim"
)]
#[case::event_per_row_fires_before_the_last_tile(
    &[("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[cdiv(B, 128), 1]>"),
      ("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", "mkt.event_signal (sev, si) <coord = [c0 / 1, 0]>;"),
      ("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", "mkt.event_wait (ev_, i) <coord = [c0 / 1, 0]>;"),
      ("uniform(1), uniform(1)", "uniform(1), uniform(3)")],
    "EventTriggerMismatch"
)]
#[case::event_waits_for_too_many_tasks(
    &[("uniform(1), uniform(1)", "uniform(1), uniform(2)")],
    "EventTriggerMismatch"
)]
#[case::event_declares_instances_nobody_signals(
    &[("mkt.events <[cdiv(B, 128), 4]>", "mkt.events <[cdiv(B, 128), 8]>")],
    "EventBoundsMismatch"
)]
#[case::wait_polls_past_last_instance(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, k) <coord = [c0 / 1, c1 / 1]>")],
    "WaitOutOfBounds"
)]
// ---- T4: ordering ----
#[case::signal_before_store_starts(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", ""),
      ("s0 = mkt.ch_pop (so)", "mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;\n            s0 = mkt.ch_pop (so)")],
    "SignalBeforeStoreComplete"
)]
#[case::signal_before_store_lands(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", ""),
      ("s2 = mkt.wait", "mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;\n            s2 = mkt.wait")],
    "SignalBeforeStoreComplete"
)]
#[case::signal_from_a_role_that_did_not_store(
    &[("mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;", ""),
      ("(x_, w1_, i, j, a_tx, b_tx)", "(x_, w1_, i, j, a_tx, b_tx, ev_)"),
      ("lb: mkt.tx <4, [64, 128], f16>)", "lb: mkt.tx <4, [64, 128], f16>, lev: mkt.events <[cdiv(B, 128), 4]>)"),
      ("mkt.for () <bound = 8>", "mkt.event_signal (lev, li, lj) <coord = [c0 / 1, c1 / 1]>;\n            mkt.for () <bound = 8>")],
    "LoadNotCovered"
)]
#[case::load_without_wait(
    &[("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", "")],
    "LoadNotCovered"
)]
#[case::wait_after_load(
    &[("mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;", ""),
      ("next = mkt.mma", "mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;\n            next = mkt.mma")],
    "LoadNotCovered"
)]
#[case::wait_for_an_earlier_tile_than_the_load(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, k) <coord = [c0 / 1, c1 / 8]>")],
    "LoadNotCovered"
)]
#[case::wait_uses_another_coordinate(
    &[("(ev_, i, k) <coord = [c0 / 1, c1 / 2]>", "(ev_, i, j) <coord = [c0 / 1, c1 / 2]>")],
    "LoadNotCovered"
)]
#[case::load_from_buffer_nobody_writes(
    &[("(h, ev, w2, y)", "(h2, ev, w2, y)"),
      ("h = mkt.alloca", "h2 = mkt.alloca : mkt.gbuffer <[B, 512], f16, gpu:0>;\n    h = mkt.alloca")],
    "ReadOfUnwrittenBuffer"
)]
fn rejects(#[case] edits: &[(&str, &str)], #[case] expected: &str) {
    let err = violation(&mutate(edits));
    let variant = format!("{err:?}");
    let variant = variant.split([' ', '(']).next().unwrap();
    assert_eq!(variant, expected, "{err}");
}

/// The two B pages of [`shared_page`] have the same type, so only their channels differ.
#[test]
fn rejects_a_page_released_to_another_channel() {
    let text = shared_page(WAIT1, WAIT2)
        .replace("(cb, wb)", "(cb, wc_)")
        .replace("(cc, wc)", "(cc, wb)")
        .replace("(cb, wc_)", "(cb, wc)");
    let err = violation(&text);
    assert!(
        matches!(err, GraphVerifyErr::PageChannelMismatch { .. }),
        "{err}"
    );
}

/// The fixture with a structured op in the second layer, which reads all 512 columns of its rows.
/// `wait` is what it waits for.
fn argmax_of_first_layer(wait: &str) -> String {
    let second = TWO_LAYER.find("    mkt.tasks @second").unwrap();
    let first = TWO_LAYER[..second].replace(
        "y: mkt.gbuffer <[B, 512], f16, gpu:0>",
        "y: mkt.gbuffer <[B], si32, gpu:0>",
    );
    format!(
        "{first}    mkt.tasks @second (h, ev, y) <grid = [cdiv(B, 128)]>
    {{
      ^second(i: mkt.coord , h_: mkt.gbuffer <[B, 512], f16, gpu:0>, ev_: mkt.events <[cdiv(B, 128), 4]>, y_: mkt.gbuffer <[B], si32, gpu:0>):
        {wait};
        mkt.argmax_rows (h_, y_, i) <tile_m = 128>;
        mkt.yield ()
    }}
}}"
    )
}

/// The Event stands for the first of four tiles in the row.
#[test]
fn rejects_waiting_for_one_tile_and_reading_the_row() {
    let text = argmax_of_first_layer("mkt.event_wait (ev_, i) <coord = [c0 / 1, 0]>");
    assert_eq!(violation(&text), GraphVerifyErr::LoadNotCovered);
}

/// Attention reads its buffers through raw addresses, so a kernel would misread one of another
/// shape or dtype without noticing.
#[rstest]
#[case::angles_of_another_head_dim("[32, 4], f32", "[32, 8], f32", "cos")]
#[case::cache_of_another_dtype("[32, 16], f16", "[32, 16], f32", "k_cache")]
fn rejects_buffers_that_attention_would_misread(
    #[case] from: &str,
    #[case] to: &str,
    #[case] name: &str,
) {
    let err = verify_text(&attention("").replace(from, to)).expect_err("it must be rejected");
    let err = cause::<AttentionOpErr>(err);
    assert!(
        matches!(err, AttentionOpErr::BufferMismatch { buffer, .. } if buffer == name),
        "{err}"
    );
}

/// The kernel would take the bits of a float for a row number.
#[test]
fn rejects_gathering_by_float_indices() {
    let text = "mkt.graph @g <inputs = 2>
{
  ^graph(table: mkt.gbuffer <[32, 16], f16, gpu:0>, idx: mkt.gbuffer <[1], f32, gpu:0>, out: mkt.gbuffer <[1, 16], f16, gpu:0>):
    mkt.tasks @gather (table, idx, out) <grid = [1]>
    {
      ^gather(i: mkt.coord , table_: mkt.gbuffer <[32, 16], f16, gpu:0>, idx_: mkt.gbuffer <[1], f32, gpu:0>, out_: mkt.gbuffer <[1, 16], f16, gpu:0>):
        mkt.gather_rows (table_, idx_, out_, i) <tile_m = 1>;
        mkt.yield ()
    }
}";
    let err = cause::<GatherRowsErr>(verify_text(text).expect_err("it must be rejected"));
    assert_eq!(err, GatherRowsErr::IndicesDType { dtype: DType::F32 });
}

#[test]
fn accepts_caches_that_only_attention_touches() {
    verify_text(&attention("")).unwrap();
}

/// No Event orders the read of `k` after the update.
#[test]
fn rejects_reading_a_cache_that_attention_updates() {
    let gather = ";
    copy = mkt.alloca : mkt.gbuffer <[1, 16], f16, gpu:0>;
    mkt.tasks @gather (k, idx, copy) <grid = [1]>
    {
      ^gather(i: mkt.coord , k_: mkt.gbuffer <[32, 16], f16, gpu:0>, idx_: mkt.gbuffer <[1], si32, gpu:0>, copy_: mkt.gbuffer <[1, 16], f16, gpu:0>):
        mkt.gather_rows (k_, idx_, copy_, i) <tile_m = 1>;
        mkt.yield ()
    }";
    let err = violation(&attention(gather));
    assert_eq!(err, GraphVerifyErr::UpdatedBufferIsShared);
}

/// An output holds garbage before the graph runs, and attention would read it as the cache.
#[test]
fn rejects_updating_an_output_in_place() {
    let text = attention("")
        .replace("<inputs = 7>", "<inputs = 6>")
        .replace("k: mkt.gbuffer <[32, 16], f16, gpu:0>, v:", "v:")
        .replace("out: mkt.gbuffer <[1, 16], f16, gpu:0>):\n    mkt.tasks", "k: mkt.gbuffer <[32, 16], f16, gpu:0>, out: mkt.gbuffer <[1, 16], f16, gpu:0>):\n    mkt.tasks");
    assert!(text.contains("k: mkt.gbuffer <[32, 16], f16, gpu:0>, out:"));
    let err = violation(&text);
    assert_eq!(err, GraphVerifyErr::UpdatedBufferIsShared);
}

/// Every SM runs its Tasks in program order. If the waiting Tasks come first, they block all SMs,
/// even though the graph of Events has no cycle.
#[test]
fn rejects_waiting_tasks_before_their_producer() {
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
    assert_eq!(violation(&swapped), GraphVerifyErr::WaitBeforeProducer);
}

/// The verifiers of the single ops do not see this.
#[test]
fn rejects_use_before_definition() {
    let cast = "narrow = mkt.tile_cast (sum) : mkt.tile <[128, 128], f16>;";
    let relu = "act = mkt.tile_relu (narrow) : mkt.tile <[128, 128], f16>;";
    let text = mutate(&[(cast, ""), (relu, &format!("{relu}\n            {cast}"))]);
    assert!(verify_text(&text).is_err());
}
