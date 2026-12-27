//! Chooses tile sizes, pipeline depth and register budgets for Hopper.
//!
//! The dialects take these numbers as parameters and prove that any choice is safe; this file is
//! where the numbers come from. The constraints behind them are derived in §3 of
//! `compiler/dialects/dialect-mks/docs/TileSelection.md`. The policy is a heuristic with two
//! cases, not a search.

use common::{Dim, TypeExt};
use dialect_mkf::ops::kernel::KernelOp;
use dialect_mkg::{ops::GraphOp, types::TensorType};
use dialect_mks::ScheduleConfig;
use dialect_mkt::{RoleBudget, WarpSpecializeConfig};
use pliron::{context::Context, operation::Operation};

use super::limits::{PAGE_POOL_BYTES, WGMMA_ROWS};
use crate::pipeline::StageConfigs;

/// Chooses the schedule and the warp specialization of a graph of fused `mkf.kernel`s.
pub fn choose_configs(ctx: &Context, graph: GraphOp) -> StageConfigs {
    if has_few_rows(ctx, graph) {
        few_row_configs()
    } else {
        many_row_configs()
    }
}

/// For large or symbolic batches: `128 × 128 × 64` tiles, two consumer warpgroups, and an Event
/// wait per stream step.
///
/// These are the dialects' defaults, where they are explained, except for two values. The
/// consumer budget of 232 registers is the largest multiple of 8 that fits next to a service
/// warpgroup of 40: `128 * 40 + 256 * 232 = 64,512` of 65,536.
fn many_row_configs() -> StageConfigs {
    StageConfigs {
        schedule: ScheduleConfig::default(),
        warps: WarpSpecializeConfig {
            // The storer template uses one page, so a second would only take SMEM from the
            // input channels.
            output_channel_depth: 1,
            smem_budget: Some(PAGE_POOL_BYTES as u64),
            ..WarpSpecializeConfig::default()
        },
    }
}

/// For small-batch decode, where every result has at most [`WGMMA_ROWS`] rows: smaller tiles
/// and one consumer warpgroup.
fn few_row_configs() -> StageConfigs {
    // The service warpgroup also runs attention and argmax on all 8 warps, which must not spill.
    // The CTA then uses `128 * (168 + 232) = 51,200` of 65,536 registers. Whether a budget
    // between 128 (`cta.rs`) and 168 would also do is not recorded.
    let service = RoleBudget::new(1, 168);
    StageConfigs {
        schedule: ScheduleConfig {
            // The fewest rows one warpgroup can compute. More would only be padding.
            tile_m: WGMMA_ROWS,
            // The narrowest tile that `check.rs` accepts, which gives the most Tasks. Tiles that
            // are too large leave SMs idle (§3.5 of `TileSelection.md`).
            tile_n: 64,
            // A weight tile of `128 * 64` f16 elements is one 16 KB load.
            tile_k: 128,
            // Wait once per Task (`enable_stream_step_wait: false`): waiting per stream step runs
            // `event_wait_acquire` + `fence.proxy.async.global` inside the K-loop, draining
            // Hopper's TMA async proxy on every step.
            enable_stream_step_wait: false,
            ..ScheduleConfig::default()
        },
        warps: WarpSpecializeConfig {
            input_channel_depth: 4,
            loader: service,
            consumer: RoleBudget::new(4, 232),
            storer: service,
            ..many_row_configs().warps
        },
    }
}

/// Whether `graph` has kernels and all their results have at most [`WGMMA_ROWS`] rows, known at
/// compile time.
fn has_few_rows(ctx: &Context, graph: GraphOp) -> bool {
    let mut kernels = graph
        .get_entry_block(ctx)
        .iter(ctx)
        .filter(|&op| Operation::is_op::<KernelOp>(op, ctx))
        .peekable();
    kernels.peek().is_some()
        && kernels.all(|op| {
            let result = op.deref(ctx).get_result(0);
            TensorType::of_value(ctx, result).is_ok_and(|ty| match ty.shape() {
                [] => true,
                [rows] | [.., rows, _] => {
                    matches!(rows, Dim::Static(m) if *m <= WGMMA_ROWS)
                }
            })
        })
}
