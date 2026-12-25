//! NVIDIA Hopper (`sm_90a`) target: extract the plan, check it against the hardware, emit Mojo.

mod check;
mod config;
mod emit;

use dialect_mkg::passes::InputSource;
use dialect_mkt::GraphOp;
use pliron::context::Context;

pub use config::{
    HOPPER_MAX_REGS_PER_CTA, HOPPER_MAX_SMEM_BYTES, HOPPER_MAX_THREADS_PER_CTA,
    HOPPER_PAGE_POOL_BYTES, HopperConfig,
};

use crate::{
    EmittedMojo, HostInit, MkgenError, extract::extract_plan, host::emit_init, plan::MegakernelPlan,
};

/// Lowers a verified Stage-B (warp-specialized) [`GraphOp`] into Hopper
/// (`sm_90a`) Mojo source code.
///
/// `init` computes the inputs of `graph` that are derived from model weights, if it has any.
/// It is emitted as a host function next to the kernel.
pub fn emit_hopper_mojo(
    ctx: &Context,
    graph: GraphOp,
    init: Option<HostInit>,
    config: &HopperConfig,
) -> Result<EmittedMojo, MkgenError> {
    config.validate()?;
    let plan = extract_plan(ctx, graph)?;
    let cta = check::check_plan(&plan)?;
    let init = init.map(|i| init_step(ctx, &plan, i)).transpose()?;
    emit::emit_source(&plan, init.as_ref(), &cta, config)
}

/// Emits `init` and matches its results with the megakernel's buffers.
fn init_step(
    ctx: &Context,
    plan: &MegakernelPlan,
    init: HostInit,
) -> Result<emit::InitStep, MkgenError> {
    // Graph inputs become the first external buffers, in order.
    let fills: Vec<(usize, usize)> = init
        .main_inputs
        .iter()
        .enumerate()
        .filter_map(|(buf, source)| match *source {
            InputSource::Init(result) => Some((result, buf)),
            InputSource::Original(_) => None,
        })
        .collect();
    // `fills` in the order of the init graph's results.
    let mut targets = fills.clone();
    targets.sort_unstable();
    let targets: Vec<usize> = targets.into_iter().map(|(_, buf)| buf).collect();
    let emitted = emit_init(ctx, init.graph, &targets)?;
    let matches = fills.len() == emitted.results.len()
        && fills.iter().all(|&(result, buf)| {
            let pair = (emitted.results.get(result), plan.external_bufs.get(buf));
            matches!(pair, (Some(r), Some(b)) if r.shape == b.shape && r.dtype == b.dtype)
        });
    if !matches {
        return Err(MkgenError::Unsupported {
            detail: "the init graph's results are not inputs of the megakernel".to_string(),
        });
    }
    Ok(emit::InitStep {
        init: emitted,
        fills,
    })
}

#[cfg(test)]
mod tests {
    use dialect_mkf::passes::{LowerOptions, fuse_graph, lower_graph};
    use dialect_mkg::passes::swiglu_fixture;
    use dialect_mks::{ScheduleConfig, passes::schedule_graph};
    use dialect_mkt::{RoleBudget, WarpSpecConfig, lower_mks_to_mkt, warp_specialize_graph};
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
    ) -> GraphOp {
        let op = parse_from_str(Operation::top_level_parser(), ctx, text).expect_ok(ctx);
        let graph = Operation::get_op::<GraphOp>(op, ctx).expect("mkt.graph");
        if let Some(cfg) = warp_cfg {
            warp_specialize_graph(ctx, graph, &cfg).expect_ok(ctx);
        }
        graph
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

    /// Emits Hopper Mojo for a verified two-layer Stage-B `mkt.graph` under
    /// both `stream_step` and `task` wait granularities.
    #[rstest]
    #[case::stream_step(TWO_LAYER.to_string(), "slot_at + 0), ti * 4 + (k // 2), UInt32(1)")]
    #[case::task_wait(two_layer_task_wait(), "slot_at + 0), ti * 1 + 0, UInt32(4)")]
    fn emits_valid_hopper_mojo(#[case] mkt_ir: String, #[case] expected_wait_snippet: &str) {
        let ctx = &mut Context::new();
        let mkt = parse_and_maybe_specialize(ctx, &mkt_ir, Some(WarpSpecConfig::default()));

        let emitted = emit_hopper_mojo(ctx, mkt, None, &HopperConfig::default()).unwrap();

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
        assert!(emitted.source.contains("def launch_two_layer_megakernel("));
        assert!(emitted.source.contains("def launch_two_layer_baseline("));
        assert!(
            emitted.source.contains(expected_wait_snippet),
            "expected `{expected_wait_snippet}` in emitted Mojo:\n{}",
            emitted.source
        );
    }

    /// The SwiGLU block exercises what the two-layer MLP does not: two products sharing A, a
    /// row sum, a side input and derived weights. Catches the schedule's page budget
    /// drifting away from what the target accepts, and init results wired to the wrong
    /// buffers. `obelisk/tests/test_swiglu_mojo.py` runs the emitted code.
    #[test]
    fn swiglu_fits_hopper() {
        let ctx = &mut Context::new();
        let (graph, split) = swiglu_fixture(ctx);
        for g in [split.init, graph] {
            lower_graph(ctx, g, &LowerOptions::default()).expect_ok(ctx);
            fuse_graph(ctx, g).expect_ok(ctx);
        }
        schedule_graph(ctx, graph, &ScheduleConfig::default()).expect_ok(ctx);
        let mkt = lower_mks_to_mkt(ctx, graph).expect_ok(ctx);
        let warp_cfg = WarpSpecConfig {
            smem_budget: Some(HOPPER_PAGE_POOL_BYTES as u64),
            ..WarpSpecConfig::default()
        };
        warp_specialize_graph(ctx, mkt, &warp_cfg).expect_ok(ctx);

        let emit = |main_inputs: &[InputSource]| {
            let init = HostInit {
                graph: split.init,
                main_inputs,
            };
            emit_hopper_mojo(ctx, mkt, Some(init), &HopperConfig::default())
        };
        let emitted = emit(&split.main_inputs).unwrap();
        assert_eq!(emitted.num_task_families, 2);
        assert!(emitted.smem_bytes <= HOPPER_PAGE_POOL_BYTES);

        // `x` is `[B, 2048]`; an init result is `[2048, 6144]`.
        let mut swapped = split.main_inputs.clone();
        swapped.swap(0, 2);
        assert!(emit(&swapped).is_err());
    }

    /// Catches accepting an unspecialized Stage-A `mkt.graph` without `WarpSpecialize`.
    #[test]
    fn rejects_stage_a_unspecialized_graph() {
        let ctx = &mut Context::new();
        let mkt = parse_and_maybe_specialize(ctx, TWO_LAYER, None);
        let err = emit_hopper_mojo(ctx, mkt, None, &HopperConfig::default()).unwrap_err();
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
        let err_smem = emit_hopper_mojo(ctx, mkt_smem, None, &HopperConfig::default()).unwrap_err();
        assert!(matches!(err_smem, MkgenError::SmemBudgetExceeded { .. }));

        // 128 * 64 + 256 * 240 = 69,632 > 65,536 regs.
        let big_reg_cfg = WarpSpecConfig {
            loader: RoleBudget::new(1, 64),
            consumer: RoleBudget::new(8, 240),
            ..WarpSpecConfig::default()
        };
        let mkt_regs = parse_and_maybe_specialize(ctx, TWO_LAYER, Some(big_reg_cfg));
        let err_regs = emit_hopper_mojo(ctx, mkt_regs, None, &HopperConfig::default()).unwrap_err();
        assert!(matches!(
            err_regs,
            MkgenError::RegisterBudgetExceeded { .. }
        ));
    }

    /// Each case is safe IR that the verifier accepts but the Hopper templates cannot
    /// express. Catches emitting a kernel that differs from what was verified.
    #[rstest]
    #[case::value_per_column(
        "narrow = mkt.tile_cast (sum) : mkt.tile <[128, 128], f16>;",
        "cols = mkt.tile_const <2.0> : mkt.tile <[128], f32>;
         scale = mkt.tile_broadcast (cols) <dims = [1]> : (mkt.tile <[128], f32>) -> (mkt.tile <[128, 128], f32>);
         scaled = mkt.tile_mul (sum, scale) : mkt.tile <[128, 128], f32>;
         narrow = mkt.tile_cast (scaled) : mkt.tile <[128, 128], f16>;"
    )]
    #[case::loop_drops_the_product("mkt.yield (wacc)", "mkt.yield (acc)")]
    #[case::load_fills_with_neg_inf(
        "<offset = [c0 * 128, c1 * 64], pad = zero>",
        "<offset = [c0 * 128, c1 * 64], pad = neg_inf>"
    )]
    #[case::two_loader_warps("<kind = loader, warps = 1,", "<kind = loader, warps = 2,")]
    #[case::budget_setmaxnreg_cannot_encode("regs = 232", "regs = 228")]
    #[case::buffers_on_the_host("gpu:0", "cpu:0")]
    fn refuses_ir_the_templates_cannot_express(#[case] from: &str, #[case] to: &str) {
        let emit = |text: &str| {
            let ctx = &mut Context::new();
            let graph = parse_and_maybe_specialize(ctx, text, Some(WarpSpecConfig::default()));
            emit_hopper_mojo(ctx, graph, None, &HopperConfig::default())
        };
        emit(TWO_LAYER).expect("the unmodified fixture is supported");

        assert!(TWO_LAYER.contains(from), "edit does not apply: {from}");
        let err = emit(&TWO_LAYER.replace(from, to)).unwrap_err();
        assert!(matches!(err, MkgenError::Unsupported { .. }), "{err}");
    }
}
