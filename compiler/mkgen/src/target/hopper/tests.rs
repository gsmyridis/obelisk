//! Tests of the whole target: IR in, Mojo or an error out. `obelisk/tests` compiles and runs what
//! is emitted.

use dialect_mkf::passes::{LowerOptions, fuse_graph, lower_graph};
use dialect_mkg::test::swiglu_fixture;
use dialect_mks::{ScheduleConfig, passes::schedule_graph};
use dialect_mkt::{
    GraphOp, RoleBudget, WarpSpecializeConfig, lower_mks_to_mkt, warp_specialize_graph,
};
use pliron::{context::Context, operation::Operation, parsable::parse_from_str, result::ExpectOk};
use rstest::rstest;

use crate::{
    CodegenErr, EmittedMojo,
    target::{MegakernelConfig, Target, nvidia::limits::PAGE_POOL_BYTES},
};

/// Two chained matrix products. The first Task family already has its roles; the second is still
/// in Stage A.
const TWO_LAYER: &str =
    include_str!("../../../../dialects/dialect-mkt/src/verify/testdata/two_layer.mkt");

fn parse_graph(ctx: &mut Context, text: &str) -> GraphOp {
    let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
    Operation::get_op::<GraphOp>(op, ctx).expect("mkt.graph")
}

/// Specializes and emits the graph in `text`.
fn emit(text: &str, warps: &WarpSpecializeConfig) -> Result<EmittedMojo, CodegenErr> {
    let ctx = &mut Context::new();
    let graph = parse_graph(ctx, text);
    warp_specialize_graph(ctx, graph, warps).expect_ok(ctx);
    Target::Hopper.emit_mojo(ctx, graph, None, &MegakernelConfig::new(Target::Hopper))
}

fn two_layer_task_wait() -> String {
    TWO_LAYER
        .replace(
            "mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 4]>;",
            "mkt.events <trigger = [uniform(1), uniform(4)]> : mkt.events <[cdiv(B, 128), 1]>;",
        )
        .replace(
            "mkt.events <[cdiv(B, 128), 4]>",
            "mkt.events <[cdiv(B, 128), 1]>",
        )
        .replace(
            "mkt.event_signal (sev, si, sj) <coord = [c0 / 1, c1 / 1]>;",
            "mkt.event_signal (sev, si) <coord = [c0 / 1, 0]>;",
        )
        .replace(
            "      ^second(i: mkt.coord , j: mkt.coord , h_: mkt.gbuffer <[B, 512], f16, gpu:0>, ev_: mkt.events <[cdiv(B, 128), 1]>, w2_: mkt.gbuffer <[512, 512], f16, gpu:0>, y_: mkt.gbuffer <[B, 512], f16, gpu:0>):\n        zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;",
            "      ^second(i: mkt.coord , j: mkt.coord , h_: mkt.gbuffer <[B, 512], f16, gpu:0>, ev_: mkt.events <[cdiv(B, 128), 1]>, w2_: mkt.gbuffer <[512, 512], f16, gpu:0>, y_: mkt.gbuffer <[B, 512], f16, gpu:0>):\n        mkt.event_wait (ev_, i) <coord = [c0 / 1, 0]>;\n        zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;",
        )
        .replace("            mkt.event_wait (ev_, i, k) <coord = [c0 / 1, c1 / 2]>;\n", "")
}

/// Catches a wait on the wrong counter, or for the wrong number of signals. The kernel would then
/// hang, or read a tile before it is written.
#[rstest]
#[case::stream_step(TWO_LAYER.to_string(), "address_at + 0), ti * 4 + (k // 2), UInt32(1)")]
#[case::task_wait(two_layer_task_wait(), "address_at + 0), ti * 1 + 0, UInt32(4)")]
fn waits_for_the_event_that_the_ir_names(#[case] text: String, #[case] wait: &str) {
    let emitted = emit(&text, &WarpSpecializeConfig::default()).unwrap();
    assert!(emitted.source.contains(wait), "{}", emitted.source);
}

/// The SwiGLU block exercises what the two-layer MLP does not: two products sharing A, a
/// row sum, a side input and derived weights. Catches the schedule's page budget
/// drifting away from what the target accepts, and init results wired to the wrong
/// buffers. `obelisk/tests/test_emitted_mojo.py` runs the emitted code.
#[test]
fn swiglu_fits_hopper() {
    let ctx = &mut Context::new();
    let (graph, mut split) = swiglu_fixture(ctx);
    for g in [split.init, graph] {
        lower_graph(ctx, g, &LowerOptions::default()).expect_ok(ctx);
        fuse_graph(ctx, g).expect_ok(ctx);
    }
    schedule_graph(ctx, graph, &ScheduleConfig::default()).expect_ok(ctx);
    let mkt = lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
    let warps = WarpSpecializeConfig {
        smem_budget: Some(PAGE_POOL_BYTES as u64),
        ..WarpSpecializeConfig::default()
    };
    warp_specialize_graph(ctx, mkt, &warps).expect_ok(ctx);

    let config = MegakernelConfig::new(Target::Hopper);
    let emitted = Target::Hopper
        .emit_mojo(ctx, mkt, Some(&split), &config)
        .unwrap();
    assert!(emitted.smem_bytes <= PAGE_POOL_BYTES);

    // `x` is `[B, 2048]`; an init result is `[2048, 6144]`.
    split.main_inputs.swap(0, 2);
    assert!(
        Target::Hopper
            .emit_mojo(ctx, mkt, Some(&split), &config)
            .is_err()
    );
}

/// Catches emitting a Stage-A family, which no warp would run.
#[test]
fn refuses_a_family_without_roles() {
    let ctx = &mut Context::new();
    let graph = parse_graph(ctx, TWO_LAYER);
    let err = Target::Hopper
        .emit_mojo(ctx, graph, None, &MegakernelConfig::new(Target::Hopper))
        .unwrap_err();
    assert!(matches!(err, CodegenErr::NotWarpSpecialized { .. }));
}

/// Catches a kernel that cannot be launched because it needs more SMEM than an SM has.
#[test]
fn refuses_more_smem_than_an_sm_has() {
    // 8 pages of 16 KB for each of A and B, and 2 of 32 KB: 320 KB.
    let warps = WarpSpecializeConfig {
        input_channel_depth: 8,
        ..WarpSpecializeConfig::default()
    };
    let err = emit(TWO_LAYER, &warps).unwrap_err();
    assert!(matches!(err, CodegenErr::SmemBudgetExceeded { .. }));
}

/// Catches role budgets whose sum exceeds the register file, which would make the consumers wait
/// forever in `setmaxnreg`.
#[test]
fn refuses_more_registers_than_an_sm_has() {
    // 128 * 64 + 256 * 240 = 69,632 of 65,536.
    let warps = WarpSpecializeConfig {
        loader: RoleBudget::new(1, 64),
        consumer: RoleBudget::new(8, 240),
        ..WarpSpecializeConfig::default()
    };
    let err = emit(TWO_LAYER, &warps).unwrap_err();
    assert!(matches!(err, CodegenErr::RegisterBudgetExceeded { .. }));
}

/// Catches a service warpgroup that would have to grow, or consumers that would have to shrink:
/// `setmaxnreg` is undefined then.
#[test]
fn refuses_a_larger_budget_for_the_loader_than_for_the_consumer() {
    let warps = WarpSpecializeConfig {
        loader: RoleBudget::new(1, 208),
        consumer: RoleBudget::new(4, 168),
        ..WarpSpecializeConfig::default()
    };
    let err = emit(TWO_LAYER, &warps).unwrap_err();
    assert!(matches!(err, CodegenErr::Unsupported { .. }), "{err}");
}

/// Each family fits alone: 128 * 40 + 256 * 232 = 64,512 and 128 * 120 + 256 * 176 = 60,416. One
/// CTA with the larger budget of each role needs 74,752. Catches blaming the first family.
#[test]
fn names_the_family_that_does_not_fit_with_the_others() {
    let warps = WarpSpecializeConfig {
        loader: RoleBudget::new(1, 120),
        consumer: RoleBudget::new(8, 176),
        ..WarpSpecializeConfig::default()
    };
    let err = emit(TWO_LAYER, &warps).unwrap_err();
    let CodegenErr::RegisterBudgetExceeded { task, .. } = err else {
        panic!("{err}");
    };
    assert_eq!(task, "second");
}

/// Each case is safe IR that the verifier accepts but the Hopper templates cannot
/// express. Catches emitting a kernel that differs from what was verified.
#[rstest]
#[case::loop_drops_the_product("mkt.yield (wacc)", "mkt.yield (acc)")]
#[case::two_loader_warps("<kind = loader, warps = 1,", "<kind = loader, warps = 2,")]
#[case::budget_setmaxnreg_cannot_encode("regs = 232", "regs = 228")]
#[case::buffers_on_the_host("gpu:0", "cpu:0")]
fn refuses_ir_the_templates_cannot_express(#[case] from: &str, #[case] to: &str) {
    assert!(TWO_LAYER.contains(from), "edit does not apply: {from}");
    let err = emit(
        &TWO_LAYER.replace(from, to),
        &WarpSpecializeConfig::default(),
    )
    .unwrap_err();
    assert!(matches!(err, CodegenErr::Unsupported { .. }), "{err}");
}

/// The tiles are square, so a bias has the right shape for a value per row too, and the verifier
/// accepts both. Catches reading one as the other.
#[rstest]
#[case::per_column(1, true)]
#[case::per_row(0, false)]
fn a_bias_is_a_value_per_column(#[case] axis: usize, #[case] accepted: bool) {
    let cast = "out = mkt.tile_cast (sum)";
    let bias_type = "mkt.gbuffer <[512], f32, gpu:0>";
    let mut text = TWO_LAYER.to_string();
    for (from, to) in [
        ("<inputs = 3>", "<inputs = 4>".to_string()),
        (", y: mkt", format!(", bias: {bias_type}, y: mkt")),
        ("@second (h, ev, w2, y)", "@second (h, ev, w2, y, bias)".to_string()),
        (
            "y_: mkt.gbuffer <[B, 512], f16, gpu:0>",
            format!("y_: mkt.gbuffer <[B, 512], f16, gpu:0>, bias_: {bias_type}"),
        ),
        (
            cast,
            format!(
                "one = mkt.load_tile (bias_, j) <offset = [c0 * 128]> : mkt.tile <[128], f32>;
                 all = mkt.tile_broadcast (one) <dims = [{axis}]> : (mkt.tile <[128], f32>) -> (mkt.tile <[128, 128], f32>);
                 biased = mkt.tile_add (sum, all) : mkt.tile <[128, 128], f32>;
                 out = mkt.tile_cast (biased)"
            ),
        ),
    ] {
        assert_eq!(text.matches(from).count(), 1, "edit does not apply: {from}");
        text = text.replace(from, &to);
    }
    match emit(&text, &WarpSpecializeConfig::default()) {
        Ok(_) => assert!(accepted),
        Err(err) => {
            assert!(matches!(err, CodegenErr::Unsupported { .. }), "{err}");
            assert!(!accepted, "{err}");
        }
    }
}

/// Catches regressions where mbarriers are re-initialized inside the per-tile loop of a whole
/// GEMM, or where row-wide signals stop coalescing into one atomic add per row per SM.
#[test]
fn whole_gemm_is_persistent_and_coalesces_row_signals() {
    let emitted = emit(&two_layer_task_wait(), &WarpSpecializeConfig::default()).unwrap();
    let k0 = emitted
        .source
        .split("def k0_tasks[with_events: Bool]")
        .nth(1)
        .and_then(|s| s.split("def k1_tasks[with_events: Bool]").next())
        .expect("first family emitted as k0_tasks");
    let init_at = k0.find("mbars[unsafe_offset=").expect("mbarrier init");
    let loop_at = k0
        .find("while task < total_tasks:")
        .expect("persistent loop");
    assert!(
        init_at < loop_at,
        "mbarriers must be initialized outside while loop"
    );
    assert!(
        k0.contains("wait_store_read()") && k0.contains("event_signal_release_add("),
        "row-wide signals should coalesce across waves:\n{k0}"
    );
}
