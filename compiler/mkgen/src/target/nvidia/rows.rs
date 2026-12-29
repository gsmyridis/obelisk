//! How many rows a graph computes, on which the tile sizes of all targets depend, and the tiles
//! that products with few rows have on all of them.

use common::{Dim, TypeExt};
use dialect_mkf::ops::kernel::KernelOp;
use dialect_mkg::{ops::GraphOp, types::TensorType};
use dialect_mks::FewRowTiles;
use pliron::{context::Context, operation::Operation};

use super::limits::TMA_MAX_BOX;

/// Whether `graph` has kernels and all their results have at most `max_rows` rows, known at
/// compile time.
pub fn has_few_rows(ctx: &Context, graph: GraphOp, max_rows: i64) -> bool {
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
                    matches!(rows, Dim::Static(m) if *m <= max_rows)
                }
            })
        })
}

/// Tiles for products of at most `max_rows` rows, on a GPU with `num_sms` SMs.
///
/// They were compared with general tiles for Qwen3-1.7B and Llama 3.2 1B: on a B200 at batch sizes
/// from 1 to 16, and on an H100 at 1 and 4.
pub fn few_row_tiles(max_rows: i64, num_sms: u32) -> FewRowTiles {
    FewRowTiles {
        max_rows,
        // 128 KB of f16, which leaves about 90 KB of SMEM for pages of weights.
        max_lhs_elems: 64 * 1024,
        num_sms: num_sms.into(),
        // 32 bytes of f16, the least that a read from HBM transfers.
        tile_n_step: 16,
        max_tile_n: TMA_MAX_BOX,
        shared_tile_n: None,
        // The group in which 4-bit weights are stored, too.
        max_tile_k: 128,
        // The widest Tasks still stream 64 steps of f16, and a single row of them takes the 128
        // bytes that TMA aligns to. Of 4-bit weights they stream a group of 128. Never tuned.
        max_rhs_bytes: 32 * 1024,
        // Both lie between products that got faster and products that got slower with general
        // tiles. Down-projection of Qwen3-1.7B, 384 steps per column: 26 us less per step of
        // the model at batch 1. Output projection of its attention, 128 steps per column:
        // 27 us more at batch 1, no change at batch 4 and 36 us less at batch 16, where it has
        // 2048 elements of the left operand per column. QKV projection at batch 16, 1024
        // elements per column: 22 us more.
        max_steps_per_column: 256,
        max_lhs_elems_per_column: 1024,
    }
}
