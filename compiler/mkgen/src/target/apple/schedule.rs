//! How many outputs a SIMD group computes at once, and how many SIMD groups share a core.
//!
//! # The cost model
//!
//! A decode step reads every weight once, and does two operations with each. All numbers here were
//! measured on an M4 Max with 32 cores ([`docs/apple/Hardware.md`]), whose GPU
//!
//! - reads 387 to 392 GB/s, and one core alone 40 GB/s,
//! - starts a dispatch behind a barrier in 1.5 us, and
//! - multiplies and adds up to 6 T `f32` elements per second (from its clock, not measured).
//!
//! So a dispatch takes about
//!
//! ```text
//! max(bytes / 390 GB/s, bytes of the busiest core / 40 GB/s, elements / 6 T/s) + 1.5 us
//! ```
//!
//! For `bf16` weights the products need 195 G elements/s, 3% of what the cores can do, so the first
//! term is the largest by far and nothing but the memory matters. That decides the rest: weights are
//! contiguous along the summed axis ([`storage`](super::storage)), every core reads at the same time,
//! and enough loads are on their way that memory never idles.
//!
//! What remains to choose is how these loads are held, and that was measured, not derived. Each lane
//! keeps an accumulator for each output of its task. If a task has too many, or a core too many SIMD
//! groups, registers are the limit before the loads are. With too few, memory idles. These are the
//! times of whole steps, in ms. Only rows of the same model and batch size can be compared:
//!
//! | model, rows       | matrix rows · SIMD groups | ms    |
//! |-------------------|---------------------------|-------|
//! | Llama 3.2 1B, 4   | **2 · 16**                | 6.84  |
//! |                   | 2 · 12                    | 7.13  |
//! |                   | 2 · 8                     | 8.30  |
//! | Llama 3.2 1B, 8   | **1 · 16**                | 7.40  |
//! |                   | 1 · 24                    | 7.44  |
//! |                   | 1 · 32                    | 7.68  |
//! | GPT-OSS 20B, 1    | **1 · 24**                | 10.80 |
//! |                   | 1 · 32                    | 10.86 |
//! |                   | 2 · 16                    | 10.93 |
//! |                   | 4 · 8                     | 11.59 |
//! | GPT-OSS 20B, 4    | **1 · 24**                | 19.99 |
//! |                   | 1 · 32                    | 20.20 |
//! |                   | 2 · 16                    | 21.13 |
//!
//! For one row of `bf16`, 4 · 8 was the best of a probe that has only the products.
//!
//! [`docs/apple/Hardware.md`]: https://github.com/gsmyridis/obelisk/blob/main/docs/apple/Hardware.md

use common::{AttentionConfig, DType, Dim};
use dialect_mkf::axis::{AxisId, AxisSet};

use super::{
    emit::matrix,
    kernel::{KernelMath, Sum, Term},
    msl,
    plan::Work,
};
use crate::elementwise::ElementwiseFn;

/// Lanes of a SIMD group.
pub const LANES: i64 = 32;

/// Cores of the largest GPU that this was measured on, an M4 Max.
const CORES: i64 = 32;

/// The most accumulators that a lane keeps for one product of a task. With 16 instead of 8, a step
/// of Llama 3.2 1B with 8 rows took 23% longer (9.87 instead of 8.04 ms, before loops were
/// unrolled).
const MAX_ACCUMULATORS: i64 = 8;

/// The most rows of a batch that one task computes, so that it reads the weights once for all of
/// them.
const MAX_ROWS: i64 = 8;

/// Which axis the lanes of a SIMD group share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lanes {
    /// The summed one. Each lane adds up its part, and the parts are added at the end. It needs
    /// operands that are contiguous along that axis.
    Summed,
    /// None. The lanes hold 8 x 8 matrices together, of which one dimension is `row`, the axis of the
    /// batch, another `column`, that of the outputs of the weights, and the third the summed one. `parts` SIMD
    /// groups share the summed axis of a tile.
    Tile {
        row: AxisId,
        column: AxisId,
        parts: i64,
        /// If 4-bit weights are unpacked into threadgroup memory, how many SIMD groups use them. Each
        /// multiplies them with other rows.
        sharing: Option<i64>,
    },
    /// The free axis that is last in memory: each lane computes other outputs.
    Free,
}

/// How a kernel is cut into tasks.
pub struct KernelSchedule {
    pub lanes: Lanes,
    /// The free axes, outermost first, and how many positions along each a task computes.
    pub tiles: Vec<(AxisId, i64)>,
    pub simdgroups: u32,
    /// Whether each core first adds up the inputs that weights with offsets are multiplied with, 64 at a
    /// time, for all its tasks.
    pub has_totals: bool,
    /// Threadgroup memory of a kernel, for those totals and for the parts of tiles.
    pub threadgroup_bytes: usize,
}

impl KernelSchedule {
    /// How the tasks are spread over the GPU.
    pub fn work(&self, math: &KernelMath) -> Work {
        let tiles = self.tiles.iter();
        let tasks = tiles.map(|&(axis, tile)| (math.size(axis).clone(), tile));
        let spread = match self.lanes {
            Lanes::Tile {
                sharing: Some(_), ..
            } => Work::per_task,
            _ => Work::per_core,
        };
        spread(tasks.collect(), self.simdgroups).with_memory(self.threadgroup_bytes)
    }
}

/// Chooses the schedule of a kernel. `free` are its free axes in the order in which its first output
/// is stored, and `is_weight(i)` says whether operand `i` is one.
pub fn schedule_kernel(
    math: &KernelMath,
    free: &[AxisId],
    lanes: Lanes,
    is_weight: impl Fn(usize) -> bool,
) -> KernelSchedule {
    if lanes == Lanes::Free {
        let last = free.len() - 1;
        let tile = |i| if i == last { LANES } else { 1 };
        let tiles = free.iter().enumerate().map(|(i, &axis)| (axis, tile(i)));
        return KernelSchedule {
            lanes,
            tiles: tiles.collect(),
            simdgroups: 8,
            has_totals: false,
            threadgroup_bytes: 0,
        };
    }

    // What a task shares between its outputs is worth sharing: it reads the weights once for several
    // rows of the batch, and a row once for several columns of the weights.
    let streamed = || (0..math.operands.len()).filter(|&i| math.is_streamed(i));
    let weight_axes = streamed()
        .filter(|&i| is_weight(i))
        .fold(AxisSet::EMPTY, |axes, i| axes.union(math.operands[i].axes));
    let column = free
        .iter()
        .copied()
        .rfind(|&axis| weight_axes.contains(axis));
    let row = free.first().copied().filter(|&axis| {
        let is_grouped = math
            .grouped
            .is_some_and(|grouped| grouped.axis == axis && grouped.size > 1);
        is_grouped || !weight_axes.is_empty() && !weight_axes.contains(axis)
    });
    if let (Some(row), Some(column)) = (row, column)
        && has_tiles(math, row, column, &is_weight)
    {
        return schedule_tiles(math, free, row, column);
    }
    let rows = match row.map(|axis| math.size(axis)) {
        None => 1,
        Some(Dim::Static(size)) => (*size).min(MAX_ROWS),
        Some(Dim::Symbolic(_)) => MAX_ROWS,
    };
    let products = column.map_or(1, |column| {
        math.sums
            .iter()
            .filter(|sum| sum.axes.contains(column))
            .count()
    });
    let products = (products as i64).max(1);
    let packed = streamed()
        .map(|i| math.operands[i].dtype)
        .find(|dtype| dtype.is_packed());
    let (streams, simdgroups) = match (packed, rows) {
        // The best of 13 cuts of Qwen3 8B, with 12.66 ms per step instead of 13.51 with (1, 24).
        (Some(DType::AFFINE4), _) => (3, 16),
        // On GPT-OSS 20B (3, 16) takes 1.4% longer than this.
        (Some(_), _) => (1, 24),
        (None, 1..=2) => (4, 8),
        (None, _) => (2, 16),
    };
    let columns = (streams.min(MAX_ACCUMULATORS / rows) / products).max(1);
    let is_small = |axis| match math.size(axis) {
        Dim::Static(size) => size / columns < CORES,
        Dim::Symbolic(_) => false,
    };
    // A core without a task reads nothing, which costs more than a task that shares less.
    let columns = match column {
        Some(column) if is_small(column) => 1,
        _ => columns,
    };
    let tile = |axis| match axis {
        _ if Some(axis) == column => columns,
        _ if Some(axis) == row => rows,
        _ => 1,
    };
    KernelSchedule {
        lanes,
        tiles: free.iter().map(|&axis| (axis, tile(axis))).collect(),
        simdgroups,
        has_totals: false,
        threadgroup_bytes: 0,
    }
}

/// Whether the sums of `math` can be products of tiles, and this is faster than adding up in each lane.
///
/// It is for steps that arithmetic limits: the chunks of a prompt, and any batch with 4-bit weights,
/// which take long to decode. For few rows with `bf16` the limit is mostly the memory, and tiles took 10%
/// longer for 8 rows of Llama 3.2 1B, and 18% for 4.
fn has_tiles(
    math: &KernelMath,
    row: AxisId,
    column: AxisId,
    is_weight: impl Fn(usize) -> bool,
) -> bool {
    let has_rows = |packed| match math.size(row) {
        Dim::Static(rows) if packed => *rows >= MIN_TILE_ROWS,
        Dim::Static(rows) => *rows > MAX_ROWS,
        Dim::Symbolic(_) => packed,
    };
    let fits = |sum: &Sum| match &sum.term {
        Term::Of(f) => !uses_weight_of(math, f, column),
        Term::Product(lhs, rhs) => {
            !uses_weight_of(math, lhs, column)
                && msl::is_identity(rhs)
                && msl::inputs(rhs).iter().all(|&i| {
                    let weight = &math.operands[i];
                    is_weight(i)
                        && has_rows(weight.dtype.is_packed())
                        && (math.grouped.is_some() || !weight.axes.contains(row))
                })
        }
    };
    matrix::is_whole(math) && math.sums.iter().all(fits)
}

/// Whether `f` depends on `column`.
fn uses_weight_of(math: &KernelMath, f: &ElementwiseFn, column: AxisId) -> bool {
    msl::inputs(f)
        .iter()
        .any(|&i| math.operands[i].axes.contains(column))
}

/// Rows below which most of a tile would be empty. Not tuned: only 4 and 8 rows were measured.
const MIN_TILE_ROWS: i64 = 3;

/// SIMD groups of a kernel whose lanes share tiles. More have too few registers for some kernels, and
/// with 24 a step of Qwen3 8B with 8 rows took 3.5% longer.
const TILE_SIMDGROUPS: i64 = 32;

/// The most tiles side by side in a task, over all its products. For the two products of a SwiGLU, 2 tiles each
/// took 8% less time than 1 with a chunk of 512 tokens of Qwen3 8B, before the weights of chunks were unpacked.
const MAX_TILES: u64 = 3;

/// Tiles side by side in a task whose summed axis is shared by several SIMD groups, and the most such
/// groups. Kernels with few outputs need this, because they have fewer tiles than there are SIMD groups.
/// It took 5% off a step of Qwen3 8B with 8 rows.
const SHARED_TILES: i64 = 2;
const MAX_PARTS: i64 = 4;

/// Threadgroup memory that totals may take, so that enough of the 32 KB is left for the parts of tiles.
const MAX_TOTAL_BYTES: i64 = 16 * 1024;

/// Tiles side by side in a task that unpacks its weights, over all its products, and the most SIMD groups that
/// share them.
///
/// Half of the time of a chunk went into unpacking the weights in registers, once for each 16 rows. For the
/// product of 512 rows with a matrix of 4096 x 12288 that took 5.84 ms, and like this it takes 4.64 ms. Other
/// shapes of that probe, as SIMD groups and tiles: 1 and 2 x 4 take 5.08 ms (with weights rounded to `bf16`,
/// which saves 0.2 ms), 2 and 2 x 4 4.82, 8 and 2 x 4 4.75, 4 and 2 x 2 5.25 (as 4 x 2 SIMD groups).
const UNPACKED_TILES: i64 = 4;
const MAX_SHARING: i64 = 4;

/// The schedule of a kernel that unpacks its weights, if it has enough rows for that.
fn schedule_unpacked(
    math: &KernelMath,
    free: &[AxisId],
    row: AxisId,
    column: AxisId,
) -> Option<KernelSchedule> {
    let row_tiles = 2;
    let rows = match (math.grouped, math.size(row)) {
        (Some(grouped), _) => grouped.size,
        (None, Dim::Static(rows)) => *rows,
        (None, Dim::Symbolic(_)) => return None,
    };
    let sharing = (rows / (row_tiles * matrix::TILE)).min(MAX_SHARING);
    let weights = matrix::packed_weights(math).len() as i64;
    if sharing == 0 || weights == 0 {
        return None;
    }
    let column_tiles = (UNPACKED_TILES / weights).max(1);
    Some(KernelSchedule {
        lanes: Lanes::Tile {
            row,
            column,
            parts: 1,
            sharing: Some(sharing),
        },
        tiles: rows_fastest(free, row, |axis| match axis {
            _ if axis == row => sharing * row_tiles * matrix::TILE,
            _ if axis == column => column_tiles * matrix::TILE,
            _ => 1,
        }),
        simdgroups: sharing as u32,
        has_totals: false,
        threadgroup_bytes: (weights * column_tiles * matrix::TILE * matrix::BLOCK * 4) as usize,
    })
}

/// The tiles of the free axes, with that of `row` last.
///
/// The rows vary fastest, so that all cores need the same weights at about the same time and find them
/// in the system level cache. With the weights fastest, the 32 tiles of a chunk of 512 tokens each read
/// them from memory.
fn rows_fastest(free: &[AxisId], row: AxisId, tile: impl Fn(AxisId) -> i64) -> Vec<(AxisId, i64)> {
    let others = free.iter().copied().filter(|&axis| axis != row);
    others.chain([row]).map(|axis| (axis, tile(axis))).collect()
}

/// The schedule of a kernel whose lanes share tiles.
fn schedule_tiles(
    math: &KernelMath,
    free: &[AxisId],
    row: AxisId,
    column: AxisId,
) -> KernelSchedule {
    if let Some(schedule) = schedule_unpacked(math, free, row, column) {
        return schedule;
    }
    let products = math
        .sums
        .iter()
        .filter(|sum| sum.axes.contains(column))
        .count() as i64;
    let most = MAX_TILES.div_ceil(products as u64) as i64;
    let shared = (SHARED_TILES / products).max(1);
    let rows = match (math.grouped, math.size(row)) {
        (Some(grouped), _) => grouped.size / matrix::TILE,
        (None, Dim::Static(rows)) if *rows > MAX_ROWS => 2,
        _ => 1,
    };
    let (tiles, parts) = match math.size(column) {
        Dim::Static(size) => {
            let row_tasks = match math.size(row) {
                Dim::Static(size) => (size / (rows * matrix::TILE)).max(1),
                Dim::Symbolic(_) => 1,
            };
            let tasks = row_tasks * size / matrix::TILE / CORES;
            // SIMD groups that share a tile meet at a barrier, which one without a group would miss.
            if tasks / shared < TILE_SIMDGROUPS && math.grouped.is_none() {
                let parts = TILE_SIMDGROUPS * shared / tasks.max(1);
                (shared, parts.clamp(1, MAX_PARTS))
            } else {
                ((tasks / TILE_SIMDGROUPS).clamp(1, most), 1)
            }
        }
        Dim::Symbolic(_) => (1, 1),
    };
    let simdgroups = TILE_SIMDGROUPS / parts * parts;
    // Each SIMD group leaves its part of every tile there.
    let tile_bytes = matrix::TILE * matrix::TILE * 4;
    let total_bytes = matrix::total_floats(math) * 4;
    // Only if all tasks have the same rows. Those of a chunk would also be too many for the memory.
    let has_all_rows = matches!(math.size(row), Dim::Static(size) if *size <= matrix::TILE);
    let has_totals = has_all_rows && (1..=MAX_TOTAL_BYTES).contains(&total_bytes);
    let part_bytes = match parts {
        1 => 0,
        _ => simdgroups * tiles * rows * products * tile_bytes,
    };
    let tile = |axis| match axis {
        _ if axis == row => rows * matrix::TILE,
        _ if axis == column => tiles * matrix::TILE,
        _ => 1,
    };
    KernelSchedule {
        lanes: Lanes::Tile {
            row,
            column,
            parts,
            sharing: None,
        },
        has_totals,
        threadgroup_bytes: (part_bytes + i64::from(has_totals) * total_bytes) as usize,
        tiles: rows_fastest(free, row, tile),
        simdgroups: simdgroups as u32,
    }
}

/// SIMD groups per core of the recurrence of a Gated DeltaNet.
pub const DELTA_SIMDGROUPS: u32 = 16;

/// SIMD groups of a core that writes a chunk of keys and values to the cache. Not tuned: it takes 16 us of a
/// layer that takes 18 ms.
pub const APPEND_SIMDGROUPS: u32 = 16;

/// How the work of attention is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSchedule {
    /// Query heads of a threadgroup. They have the same keys and values.
    pub queries: i64,
    /// Threadgroups that share the cached tokens of one query head. Above 1, a second dispatch
    /// merges what they found.
    pub parts: i64,
    pub simdgroups: u32,
}

/// Tasks that keep the memory busy: two for each of 32 cores. With 64 query heads in pairs and 1024
/// tokens, 64 tasks took 27 us and 128 took 26 us.
const ATTENTION_TASKS: i64 = 64;

/// Bytes of threadgroup memory that Metal allows a kernel.
const MAX_THREADGROUP_BYTES: i64 = 32 * 1024;

/// Tokens up to which attention is limited by latency, so that a merge would cost more than it
/// saves. At 32 tokens one part takes 5 us and four take 7 us, and at 256 it is 11 us and 8 us.
const MIN_TOKENS_TO_SPLIT: i64 = 128;

/// Chooses the schedule of attention over at most `max_tokens` cached tokens.
pub fn schedule_attention(
    config: AttentionConfig,
    batch: &Dim,
    max_tokens: &Dim,
) -> AttentionSchedule {
    let batch = match batch {
        Dim::Static(rows) => *rows,
        Dim::Symbolic(_) => MAX_ROWS,
    };
    let has_tasks_for = |queries| batch * config.num_heads / queries >= ATTENTION_TASKS;
    let queries = match config.group_size() {
        // Reads the keys and values of a group once instead of twice. It needs registers for twice as many
        // sums, so it only pays if it leaves enough tasks.
        group if group % 4 == 0 && has_tasks_for(4) => 4,
        group if group % 2 == 0 => 2,
        _ => 1,
    };
    let tokens = match (max_tokens, config.sliding_window) {
        (Dim::Static(max), Some(window)) => Some(window.min(*max)),
        (Dim::Static(max), None) => Some(*max),
        (Dim::Symbolic(_), window) => window,
    };
    let is_short = tokens.is_some_and(|tokens| tokens <= MIN_TOKENS_TO_SPLIT);
    let tasks = batch * config.num_heads / queries;
    let parts = if is_short {
        1
    } else {
        (ATTENTION_TASKS / tasks).clamp(1, 8)
    };
    let fits = |simdgroups: i64| {
        simdgroups * queries * partial_floats(config) * 4 <= MAX_THREADGROUP_BYTES
    };
    let simdgroups = if is_short || queries == 4 || !fits(16) {
        8
    } else {
        16
    };
    AttentionSchedule {
        queries,
        parts,
        simdgroups,
    }
}

/// Elements that hold what one SIMD group or part found for one query head: the weighted sum of the
/// values, the largest score and the sum of the weights. Rounded up, so that vectors are aligned.
pub fn partial_floats(config: AttentionConfig) -> i64 {
    config.head_dim + 4
}
