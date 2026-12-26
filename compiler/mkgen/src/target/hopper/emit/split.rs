//! Splitting one Task over several SMs, when a graph has too few Tasks to fill the GPU.
//!
//! In small-batch decode a matrix product has a single row of tiles, so its grid may be smaller
//! than the number of SMs, and the idle SMs read no weights. Splitting shares the work of each
//! Task among `split` SMs, in two phases:
//!
//! 1. Part `s` of a Task handles its share of the reduction, writes `f32` partial results to
//!    scratch memory and signals the Task's part counter.
//! 2. One SM waits for all `split` parts, adds them in order `0..split`, and finishes the Task.
//!    The fixed order makes the result deterministic.
//!
//! For a GEMM the reduction is the summed axis `K` (Split-K, `gemm/split_k.rs`). For attention
//! it is the cached tokens (Split-KV, `attention.rs`).
//!
//! Both phases run on every SM, first all its parts, then all its merges, so a waiting SM never
//! holds back a part.

use common::Dim;
use dialect_mkt::BoundExpr;

use super::family::LoweredFamily;
use crate::{
    plan::{
        AttentionTask, GemmTask, MegakernelPlan, TaskCoord, TaskFamily, TaskKind, TileTransfer,
    },
    target::hopper::config::HopperConfig,
};

pub fn is_split(family: &LoweredFamily) -> bool {
    family.split > 1
}

/// The number of SMs that share each Task of a family, or `1` if its Tasks stay whole.
pub fn split_factor(plan: &MegakernelPlan, task: &TaskFamily, config: &HopperConfig) -> usize {
    let num_sms = config.num_sms as usize;
    match &task.kind {
        TaskKind::Gemm(g) => split_k(plan, g, num_sms, config.max_split_k as usize),
        TaskKind::Attention(a) => split_kv(a, num_sms, config.max_split_kv as usize),
        TaskKind::Gather(_) | TaskKind::Argmax(_) => 1,
    }
}

/// The largest factor that divides the stream steps evenly, leaves at least two to each part
/// and needs no more SMs than there are.
fn split_k(plan: &MegakernelPlan, t: &GemmTask, num_sms: usize, max_split: usize) -> usize {
    let (Some(num_tasks), BoundExpr::Static(num_steps)) = (static_grid(&t.grid), &t.num_steps)
    else {
        return 1;
    };
    // The second phase addresses the result and the side tiles without TMA, by row and column of
    // a static 2D tensor.
    let shape = &plan.buffer(t.store.buffer).shape;
    let is_static_2d = matches!(shape[..], [Dim::Static(_), Dim::Static(_)]);
    let is_grid_tile = |transfer: &TileTransfer| {
        transfer.offsets
            == [
                Some((TaskCoord::GridRow, t.bm)),
                Some((TaskCoord::GridColumn, t.bn)),
            ]
    };
    if !is_static_2d || !is_grid_tile(&t.store) || !t.side.iter().all(|s| is_grid_tile(&s.load)) {
        return 1;
    }
    let num_steps = *num_steps as usize;
    let most = max_split.min(num_sms / num_tasks);
    (2..=most)
        .rev()
        .find(|&s| num_steps.is_multiple_of(s) && num_steps / s >= 2)
        .unwrap_or(1)
}

/// As many parts as there are SMs for. The runtime divides the tokens, whose number is only
/// known at run time.
fn split_kv(a: &AttentionTask, num_sms: usize, max_split: usize) -> usize {
    let grid = [a.grid_m.clone(), BoundExpr::Static(a.config.num_kv_heads)];
    match static_grid(&grid) {
        Some(num_tasks) if a.tile_m == 1 => (num_sms / num_tasks).clamp(1, max_split),
        _ => 1,
    }
}

/// Number of Tasks of a static, non-empty grid.
fn static_grid(grid: &[BoundExpr; 2]) -> Option<usize> {
    let [BoundExpr::Static(m), BoundExpr::Static(n)] = grid else {
        return None;
    };
    Some((m * n) as usize).filter(|&num_tasks| num_tasks > 0)
}
