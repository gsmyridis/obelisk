//! Chooses tile sizes, pipeline depth and register budgets for Hopper.
//!
//! The dialects take these numbers as parameters and prove that any choice is safe; this file is
//! where the numbers come from. The constraints behind them are derived in §3 of
//! `compiler/dialects/dialect-mks/docs/TileSelection.md`. The policy is a heuristic with two
//! cases, not a search.

use dialect_mkg::ops::GraphOp;
use dialect_mks::{FewRowTiles, ManyColumnTiles, ScheduleConfig};
use dialect_mkt::{RoleBudget, WarpSpecializeConfig};
use pliron::context::Context;

use super::limits::NUM_SMS;
use crate::{
    pipeline::StageConfigs,
    target::nvidia::{
        emit::gemm::shared_rhs,
        limits::{MIN_MMA_ROWS, PAGE_POOL_BYTES},
        rows::{few_row_tiles, has_few_rows},
    },
};

/// The most rows that the threads of an SM multiply as fast as its weights arrive.
///
/// An SM's share of the memory bandwidth is 3.35 TB/s / 132 = 25 GB/s, or 6.4 weights of bf16 per
/// clock at 1.98 GHz. The threads take `(49 + 15 * rows) / 1000` clocks per weight, which was fitted
/// on a B200 (`swaps_few_rows` of Blackwell).
const MAX_PLAIN_ROWS: i64 = 7;

/// Chooses the schedule and the warp specialization of a graph of fused `mkf.kernel`s.
pub fn choose_configs(ctx: &Context, graph: GraphOp) -> StageConfigs {
    if has_few_rows(ctx, graph, MIN_MMA_ROWS) {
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

/// For small-batch decode, where every result has at most [`MIN_MMA_ROWS`] rows: smaller tiles
/// and one consumer warpgroup.
fn few_row_configs() -> StageConfigs {
    // The service warpgroup also runs attention and argmax on all 8 warps, which must not spill.
    // The CTA then uses `128 * (168 + 232) = 51,200` of 65,536 registers. Whether a budget
    // between 128 (`cta.rs`) and 168 would also do is not recorded.
    let service = RoleBudget::new(1, 168);
    StageConfigs {
        schedule: ScheduleConfig {
            // The fewest rows one warpgroup can compute. More would only be padding.
            tile_m: MIN_MMA_ROWS,
            // The narrowest tile that `check.rs` accepts, which gives the most Tasks. Tiles that
            // are too large leave SMs idle (§3.5 of `TileSelection.md`).
            tile_n: 64,
            // A weight tile of `128 * 64` f16 elements is one 16 KB load.
            tile_k: 128,
            // Wait once per Task (`enable_stream_step_wait: false`): waiting per stream step runs
            // `event_wait_acquire` + `fence.proxy.async.global` inside the K-loop, draining
            // Hopper's TMA async proxy on every step.
            enable_stream_step_wait: false,
            // The last projection, where every SM still has at least two Tasks with twice the
            // columns. A decode step of Qwen3-1.7B became 5, 37 and 56 us shorter on an H100 at
            // batch 1, 4 and 16. At 1 and 4 the alternative were tiles for few rows, whose Tasks
            // do not overlap on an SM. On a B200, those are the faster ones.
            many_cols: Some(ManyColumnTiles {
                min_cols: 2 * 128 * i64::from(NUM_SMS),
                tile_n: 128,
            }),
            few_rows: Some(FewRowTiles {
                shared_tile_n: Some(shared_rhs::TILE_N),
                ..few_row_tiles(MAX_PLAIN_ROWS, NUM_SMS)
            }),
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
