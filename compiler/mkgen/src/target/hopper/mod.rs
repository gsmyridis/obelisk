//! NVIDIA Hopper (`sm_90a`) target: extract the plan, check it against the hardware, emit Mojo.

mod check;
mod config;
mod emit;

use dialect_mkt::MktGraphOp;
use pliron::context::Context;

pub use config::{
    HOPPER_MAX_REGS_PER_CTA, HOPPER_MAX_SMEM_BYTES, HOPPER_MAX_THREADS_PER_CTA, HopperConfig,
};

use crate::{EmittedMojo, MkgenError, RuntimeModule, extract::extract_plan};

/// Runtime primitives imported by every emitted Hopper megakernel.
const RUNTIME: RuntimeModule = RuntimeModule {
    name: "obelisk_sm90",
    source: include_str!("runtime/obelisk_sm90.mojo"),
};

/// Lowers a verified Stage-B (warp-specialized) [`MktGraphOp`] into Hopper
/// (`sm_90a`) Mojo source code.
pub fn emit_hopper_mojo(
    ctx: &Context,
    graph: MktGraphOp,
    config: &HopperConfig,
) -> Result<EmittedMojo, MkgenError> {
    config.validate()?;
    let plan = extract_plan(ctx, graph)?;
    let cta = check::check_plan(&plan)?;
    Ok(emit::emit_source(&plan, &cta, config))
}

#[cfg(test)]
mod tests {
    use dialect_mkt::{RoleBudget, WarpSpecConfig, warp_specialize_graph};
    use pliron::{
        context::Context, operation::Operation, parsable::parse_from_str, result::ExpectOk,
    };
    use rstest::rstest;

    use super::*;

    const TWO_LAYER: &str =
        include_str!("../../../../dialects/dialect-mkt/src/verify/testdata/two_layer.mkt");

    fn parse_and_maybe_specialize(
        ctx: &mut Context,
        text: &str,
        warp_cfg: Option<WarpSpecConfig>,
    ) -> MktGraphOp {
        let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
        let graph = Operation::get_op::<MktGraphOp>(op, ctx).expect("mkt.graph");
        if let Some(cfg) = warp_cfg {
            warp_specialize_graph(ctx, graph, &cfg).expect_ok(ctx);
        }
        graph
    }

    fn two_layer_task_wait() -> String {
        TWO_LAYER
            .replace(
                "mkt.event_family <[uniform(1), uniform(1)]> : mkt.event <[cdiv(B, 128), 4]>;",
                "mkt.event_family <[uniform(1), uniform(4)]> : mkt.event <[cdiv(B, 128), 1]>;",
            )
            .replace(
                "mkt.event <[cdiv(B, 128), 4]>",
                "mkt.event <[cdiv(B, 128), 1]>",
            )
            .replace(
                "mkt.event_signal (sev, si, sj) <[c0 / 1, c1 / 1]>;",
                "mkt.event_signal (sev, si) <[c0 / 1, 0]>;",
            )
            .replace(
                "      ^second(i: mkt.coord , j: mkt.coord , h_: mkt.gbuffer <[B, 512], f16, gpu:0>, ev_: mkt.event <[cdiv(B, 128), 1]>, w2_: mkt.gbuffer <[512, 512], f16, gpu:0>, y_: mkt.gbuffer <[B, 512], f16, gpu:0>):\n        zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;",
                "      ^second(i: mkt.coord , j: mkt.coord , h_: mkt.gbuffer <[B, 512], f16, gpu:0>, ev_: mkt.event <[cdiv(B, 128), 1]>, w2_: mkt.gbuffer <[512, 512], f16, gpu:0>, y_: mkt.gbuffer <[B, 512], f16, gpu:0>):\n        mkt.event_wait (ev_, i) <[c0 / 1, 0]>;\n        zero = mkt.tile_zero : mkt.tile <[128, 128], f32>;",
            )
            .replace("            mkt.event_wait (ev_, i, k) <[c0 / 1, c1 / 2]>;\n", "")
    }

    /// Emits Hopper Mojo for a verified two-layer Stage-B `mkt.graph` under
    /// both `stream_step` and `task` wait granularities.
    #[rstest]
    #[case::stream_step(TWO_LAYER.to_string(), "ev_0, ti * 4 + (k // 2), UInt32(1)")]
    #[case::task_wait(two_layer_task_wait(), "ev_0, ti * 1 + 0, UInt32(4)")]
    fn emits_valid_hopper_mojo(#[case] mkt_ir: String, #[case] expected_wait_snippet: &str) {
        let ctx = &mut Context::new();
        let mkt = parse_and_maybe_specialize(ctx, &mkt_ir, Some(WarpSpecConfig::default()));

        let emitted = emit_hopper_mojo(ctx, mkt, &HopperConfig::default()).unwrap();

        assert_eq!(emitted.graph_name, "two_layer");
        assert_eq!(emitted.num_task_families, 2);
        assert_eq!(emitted.num_event_families, 1);
        // 4*16KB (A) + 4*16KB (B) + 2*32KB (Out) = 192 KB
        assert_eq!(emitted.smem_bytes, 192 * 1024);
        assert_eq!(emitted.threads_per_cta, 384);
        assert_eq!(emitted.register_budget_per_cta, 128 * 40 + 256 * 232);

        assert!(emitted.source.contains("def two_layer_megakernel("));
        assert!(emitted.source.contains("def two_layer_baseline_k0("));
        assert!(emitted.source.contains("def two_layer_baseline_k1("));
        assert!(emitted.source.contains("def run_two_layer_megakernel("));
        assert!(emitted.source.contains("def run_two_layer_baseline("));
        assert!(emitted.source.contains("K0_APPLY_RELU = True"));
        assert!(emitted.source.contains("K1_APPLY_RELU = False"));
        assert!(
            emitted.source.contains(expected_wait_snippet),
            "expected `{expected_wait_snippet}` in emitted Mojo:\n{}",
            emitted.source
        );
    }

    /// Catches accepting an unspecialized Stage-A `mkt.graph` without `WarpSpecialize`.
    #[test]
    fn rejects_stage_a_unspecialized_graph() {
        let ctx = &mut Context::new();
        let mkt = parse_and_maybe_specialize(ctx, TWO_LAYER, None);
        let err = emit_hopper_mojo(ctx, mkt, &HopperConfig::default()).unwrap_err();
        assert!(matches!(err, MkgenError::NotWarpSpecialized { .. }));
    }

    /// Catches exceeding Hopper's 227 KB dynamic SMEM limit or 65536 CTA register budget.
    #[test]
    fn rejects_hopper_smem_and_register_overflow() {
        let ctx = &mut Context::new();

        // Depth 8 on A/B (128+128 KB) + 2*32 KB Out = 320 KB > 227 KB.
        let big_smem_cfg = WarpSpecConfig {
            input_channel_depth: 8,
            ..WarpSpecConfig::default()
        };
        let mkt_smem = parse_and_maybe_specialize(ctx, TWO_LAYER, Some(big_smem_cfg));
        let err_smem = emit_hopper_mojo(ctx, mkt_smem, &HopperConfig::default()).unwrap_err();
        assert!(matches!(err_smem, MkgenError::SmemBudgetExceeded { .. }));

        // 128 * 64 + 256 * 240 = 69,632 > 65,536 regs.
        let big_reg_cfg = WarpSpecConfig {
            loader: RoleBudget::new(1, 64),
            consumer: RoleBudget::new(8, 240),
            ..WarpSpecConfig::default()
        };
        let mkt_regs = parse_and_maybe_specialize(ctx, TWO_LAYER, Some(big_reg_cfg));
        let err_regs = emit_hopper_mojo(ctx, mkt_regs, &HopperConfig::default()).unwrap_err();
        assert!(matches!(
            err_regs,
            MkgenError::RegisterBudgetExceeded { .. }
        ));
    }

    /// Each case is safe IR that the verifier accepts but the Hopper templates cannot
    /// express. Catches emitting a kernel that differs from what was verified.
    #[rstest]
    #[case::relu_result_is_unused("mkt.write_page (act, o0)", "mkt.write_page (narrow, o0)")]
    #[case::result_is_rounded_twice(
        "narrow = mkt.tile_cast (sum) : mkt.tile <[128, 128], f16>;",
        "coarse = mkt.tile_cast (sum) : mkt.tile <[128, 128], bf16>;
         narrow = mkt.tile_cast (coarse) : mkt.tile <[128, 128], f16>;"
    )]
    #[case::loop_drops_the_product("mkt.yield (wacc)", "mkt.yield (acc)")]
    #[case::load_fills_with_neg_inf(
        "[c0 * 128, c1 * 64]> <zero>",
        "[c0 * 128, c1 * 64]> <neg_inf>"
    )]
    #[case::two_loader_warps("<loader, warps = 1,", "<loader, warps = 2,")]
    #[case::budget_setmaxnreg_cannot_encode("regs = 232", "regs = 228")]
    #[case::buffers_on_the_host("gpu:0", "cpu:0")]
    fn refuses_ir_the_templates_cannot_express(#[case] from: &str, #[case] to: &str) {
        let emit = |text: &str| {
            let ctx = &mut Context::new();
            let graph = parse_and_maybe_specialize(ctx, text, Some(WarpSpecConfig::default()));
            emit_hopper_mojo(ctx, graph, &HopperConfig::default())
        };
        emit(TWO_LAYER).expect("the unmodified fixture is supported");

        assert!(TWO_LAYER.contains(from), "edit does not apply: {from}");
        let err = emit(&TWO_LAYER.replace(from, to)).unwrap_err();
        assert!(matches!(err, MkgenError::Unsupported { .. }), "{err}");
    }
}
