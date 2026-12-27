//! Chooses tile sizes, pipeline depth and register budgets for Blackwell.
//!
//! The constraints are those of Hopper, derived in §3 of
//! `compiler/dialects/dialect-mks/docs/TileSelection.md`, except that products take no registers.
//! No choice here has been measured on a GPU yet.

use dialect_mkg::ops::GraphOp;
use dialect_mks::{FewRowTiles, ScheduleConfig};
use dialect_mkt::{RoleBudget, WarpSpecializeConfig};
use pliron::context::Context;

use super::limits::{MAX_REGS_PER_THREAD, NUM_SMS};
use crate::{
    pipeline::StageConfigs,
    target::nvidia::{limits::PAGE_POOL_BYTES, rows::has_few_rows},
};

/// The fewest rows one `tcgen05.mma` computes.
const MIN_ROWS: i64 = 64;

/// Chooses the schedule and the warp specialization of a graph of fused `mkf.kernel`s.
pub fn choose_configs(ctx: &Context, graph: GraphOp) -> StageConfigs {
    if has_few_rows(ctx, graph, MIN_ROWS) {
        few_row_configs()
    } else {
        many_row_configs()
    }
}

/// For large or symbolic batches: the dialects' default tile of `128 × 128 × 64`, whose 128 rows
/// are what one `tcgen05.mma` computes at full speed.
pub(super) fn many_row_configs() -> StageConfigs {
    // Two warpgroups leave each thread all the registers it can have, so roles do not compete for
    // them. One warpgroup reaches all of tensor memory, and a second would only read the same.
    let regs = MAX_REGS_PER_THREAD;
    StageConfigs {
        schedule: ScheduleConfig::default(),
        warps: WarpSpecializeConfig {
            loader: RoleBudget::new(1, regs),
            consumer: RoleBudget::new(4, regs),
            storer: RoleBudget::new(1, regs),
            // The storer template uses one page, so a second would only take SMEM from the
            // input channels.
            output_channel_depth: 1,
            smem_budget: Some(PAGE_POOL_BYTES as u64),
            ..WarpSpecializeConfig::default()
        },
    }
}

/// For small-batch decode, where every result has at most [`MIN_ROWS`] rows. The memory bandwidth
/// limits such a graph, not the tensor cores, so the tiles are those that keep the most SMs
/// loading weights. The reasons are the same as for Hopper.
fn few_row_configs() -> StageConfigs {
    StageConfigs {
        schedule: ScheduleConfig {
            // More rows would only be padding.
            tile_m: MIN_ROWS,
            // The narrowest tile that `check.rs` accepts, which gives the most Tasks.
            tile_n: 64,
            // A weight tile of `128 * 64` f16 elements is one 16 KB load.
            tile_k: 128,
            // Split-K and Split-KV already keep most SMs busy, so a wait per step would pay for a
            // fence and gain nothing.
            enable_stream_step_wait: false,
            few_rows: Some(FewRowTiles {
                // By an estimate, multiplying more rows without tensor cores takes longer than
                // loading the weights. Never tuned; the kernel can do up to 16.
                max_rows: 8,
                // 128 KB of f16, which leaves about 90 KB of SMEM for pages of weights.
                max_lhs_elems: 64 * 1024,
                max_tasks: NUM_SMS.into(),
                // 32 bytes of f16, the least that a read from HBM transfers.
                tile_n_step: 16,
                // A product that needs more has more weights than latency to save on, and its
                // sums would take ever more SMEM. Never tuned.
                max_tile_n: 64,
                tile_k: 128,
            }),
            ..ScheduleConfig::default()
        },
        warps: WarpSpecializeConfig {
            input_channel_depth: 4,
            ..many_row_configs().warps
        },
    }
}
