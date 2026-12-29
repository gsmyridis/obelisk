//! The plan: a Stage-B `mkt.graph` as plain data, shared by every target.
//!
//! [`extract_plan`](crate::extract::extract_plan) turns the verified IR into a
//! [`MegakernelPlan`], and a target's templates read nothing else. The plan holds no hardware
//! limits; each target checks it against its own. Its vocabulary follows `CONTEXT.md`:
//!
//! ```text
//! MegakernelPlan
//!   Buffer             a tensor in HBM, referred to by a BufferId
//!   EventFamily        a grid of Event counters, referred to by an EventRef
//!   TaskFamily         the Tasks of one kernel: what they wait for, do and signal
//!     GemmTask           matrix products with a fused epilogue, run by three roles
//!       TileInput          a Channel and the TileTransfer that fills its pages
//!       ElementwiseFn      the math of a row sum or of the epilogue
//!       IndexRead          which matrix of a stack, such as an expert, the Task takes its tiles from
//!     ElementwiseTask    sums over an axis and elementwise math, without a matrix product
//!     GatherTask, AttentionTask, ArgmaxTask, TopKSoftmaxTask
//!                        structured ops: one runtime call per Task
//!     Split              how several SMs share each Task
//! ```

use std::collections::HashSet;

use common::{AttentionConfig, DType, Device, Dim};
use dialect_mkt::{BoundExpr, DimTriggerCount, RoleBudget};

use crate::elementwise::ElementwiseFn;

/// Everything a target needs to emit one verified Stage-B `mkt.graph`.
#[derive(Debug, Clone)]
pub struct MegakernelPlan {
    pub graph_name: String,
    /// Sorted names of the symbolic dimensions (e.g. `["B"]`), whose sizes arrive at launch.
    pub sym_dims: Vec<String>,
    /// Arguments of `mkt.graph`, which the caller provides: the inputs, then the outputs.
    pub external_buffers: Vec<Buffer>,
    /// Intermediate tensors (`mkt.alloca`), which the emitted host code allocates.
    pub internal_buffers: Vec<Buffer>,
    /// `mkt.events` declarations. An [`EventRef`] refers to one by its index.
    pub events: Vec<EventFamily>,
    /// `mkt.tasks` in program order, so a producer comes before its consumers.
    pub tasks: Vec<TaskFamily>,
}

impl MegakernelPlan {
    pub fn buffer(&self, id: BufferId) -> &Buffer {
        match id {
            BufferId::External(i) => &self.external_buffers[i],
            BufferId::Internal(i) => &self.internal_buffers[i],
        }
    }

    /// Every buffer, the external ones first.
    pub fn buffers(&self) -> impl Iterator<Item = (BufferId, &Buffer)> {
        let external = self.external_buffers.iter().enumerate();
        let internal = self.internal_buffers.iter().enumerate();
        external
            .map(|(i, b)| (BufferId::External(i), b))
            .chain(internal.map(|(i, b)| (BufferId::Internal(i), b)))
    }

    /// Every buffer that a Task writes, caches included.
    pub fn written_buffers(&self) -> HashSet<BufferId> {
        self.tasks.iter().flat_map(TaskFamily::written).collect()
    }
}

// =======================================================================
// Buffers and Events
// =======================================================================

/// A tensor in HBM, stored row-major. `shape` and `dtype` say what is stored, which for 4-bit
/// weights is a matrix of 32-bit words.
#[derive(Debug, Clone)]
pub struct Buffer {
    /// Its name in emitted code.
    pub name: String,
    pub shape: Vec<Dim>,
    pub dtype: DType,
    pub device: Device,
}

/// Refers to a [`Buffer`] of a [`MegakernelPlan`] by its position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferId {
    External(usize),
    Internal(usize),
}

/// A grid of Events (`mkt.events`): one counter per coordinate.
#[derive(Debug, Clone)]
pub struct EventFamily {
    pub bounds: Vec<BoundExpr>,
    /// Trigger count along each dimension of the grid. An Event's count is their product.
    pub triggers: Vec<DimTriggerCount>,
}

/// The Event that a Task waits on or signals, as a function of the Task's coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventRef {
    /// Index in [`MegakernelPlan::events`].
    pub family: usize,
    /// For each dimension of the Event grid `Some((c, d))` for `c / d`, or `None` for `0`.
    pub coords: Vec<Option<(TaskCoord, i64)>>,
}

/// A coordinate of a Task, or of one of its stream steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskCoord {
    /// Coordinate 0 of the grid: which rows of the result the Task computes.
    GridRow,
    /// Coordinate 1 of the grid.
    GridColumn,
    StreamStep,
    /// `GridRow / n`. A result `[B, n, N]` counts as a matrix of `B * n` rows, one per Task, and
    /// this is the position along `B`.
    RowQuotient(i64),
    /// `GridRow % n`: the position along the `n` of such a result.
    RowRemainder(i64),
}

// =======================================================================
// Task Families
// =======================================================================

/// The Tasks of one kernel (`mkt.tasks`), which differ only in their grid coordinates.
#[derive(Debug, Clone)]
pub struct TaskFamily {
    /// Position in [`MegakernelPlan::tasks`].
    pub index: usize,
    pub name: String,
    /// Events a Task awaits before it starts (`wait = task`).
    pub task_waits: Vec<EventRef>,
    /// Events a Task signals after its writes reach memory.
    pub signals: Vec<EventRef>,
    pub kind: TaskKind,
    /// How several SMs share each Task, or `None` if one SM runs it from start to finish.
    pub split: Option<Split>,
}

/// The reduction of each Task is shared by several SMs: the outcome of
/// [`split_reductions`](mod@dialect_mkt::passes::split_reductions).
///
/// Each part first does the `task_waits` of the family, then its share of the reduction. A merge
/// waits for all parts, finishes the Task and does the `signals`. The IR has a `mkt.tasks` for the
/// parts and one for the merges; the plan has one family, because they are two halves of the same
/// kernel template.
#[derive(Debug, Clone)]
pub struct Split {
    /// Number of parts of each Task.
    pub num_parts: i64,
    /// Where the parts write their `f32` partial results: `[num_parts, rows, cols]` for each product
    /// of a GEMM, then `[num_parts, grid[0], grid[1], bm]` for each of its row sums.
    /// Attention has a single buffer `[rows, kv_heads, num_parts, group, head_dim + 4]`.
    pub partials: Vec<BufferId>,
    /// The Event family that counts the finished parts. Its grid is that of the Tasks, with a third
    /// dimension of size 1.
    pub finished_parts: usize,
}

/// What the Tasks of a family compute.
#[derive(Debug, Clone)]
pub enum TaskKind {
    Gemm(Box<GemmTask>),
    Elementwise(ElementwiseTask),
    Gather(GatherTask),
    Attention(AttentionTask),
    Argmax(ArgmaxTask),
    TopKSoftmax(TopKSoftmaxTask),
}

impl TaskFamily {
    /// The buffers that the family fills, which have the same rows. For the KV caches, see
    /// [`updated`](Self::updated).
    pub fn outputs(&self) -> Vec<BufferId> {
        match &self.kind {
            TaskKind::Gemm(g) => vec![g.store.buffer],
            TaskKind::Elementwise(e) => vec![e.out],
            TaskKind::Gather(g) => vec![g.out],
            TaskKind::Attention(a) => vec![a.out],
            TaskKind::Argmax(a) => vec![a.out],
            TaskKind::TopKSoftmax(t) => vec![t.probs, t.indices],
        }
    }

    /// The buffers that the family reads and changes in place: the KV caches of attention.
    pub fn updated(&self) -> Vec<BufferId> {
        match &self.kind {
            TaskKind::Attention(a) => vec![a.inputs.k_cache, a.inputs.v_cache],
            _ => vec![],
        }
    }

    /// Every buffer that the family writes.
    pub fn written(&self) -> impl Iterator<Item = BufferId> {
        self.outputs().into_iter().chain(self.updated())
    }

    /// Tasks along each axis of the grid, before they are split.
    pub fn grid(&self) -> Vec<BoundExpr> {
        match &self.kind {
            TaskKind::Gemm(g) => g.grid.to_vec(),
            TaskKind::Elementwise(e) => e.grid.to_vec(),
            TaskKind::Gather(g) => vec![g.grid_m.clone()],
            TaskKind::Attention(a) => {
                vec![a.grid_m.clone(), BoundExpr::Static(a.config.num_kv_heads)]
            }
            TaskKind::Argmax(a) => vec![a.grid_m.clone()],
            TaskKind::TopKSoftmax(t) => vec![t.grid_m.clone()],
        }
    }

    pub fn as_gemm(&self) -> Option<&GemmTask> {
        match &self.kind {
            TaskKind::Gemm(g) => Some(g),
            _ => None,
        }
    }
}

/// A warp-specialized Task around one or more matrix products. Its consumer computes, for a tile
/// `[bm, bn]` streamed over `k`:
///
/// ```text
/// product_i[m, n] = sum_k  A_k @ B_i_k, or lhs_map(A_k) @ B_i_k
/// row_sum_j[m]    = sum_k,c  row_sums_j(A_k[m, c])
/// out[m, n]       = epilogue(product_*[m, n], row_sum_*[m], side_*[m, n], side_*[n] or side_*[m])
/// ```
#[derive(Debug, Clone)]
pub struct GemmTask {
    /// Number of tiles along the rows and the columns of the result.
    pub grid: [BoundExpr; 2],
    /// Number of stream steps.
    pub num_steps: BoundExpr,
    /// Tile sizes: rows of the result, columns of the result, and the summed axis per step.
    pub bm: i64,
    pub bn: i64,
    pub bk: i64,
    pub accum_dtype: DType,
    /// Left operand `[bm, bk]` of every product, loaded once per stream step.
    pub a: TileInput,
    /// What is done to the left operand before it is multiplied, if anything. The row sums do not
    /// see it.
    pub lhs_map: Option<LhsMap>,
    /// Right operands `[bk, bn]`, one per product, loaded once per stream step. If `rhs` is not
    /// [`RhsFormat::Plain`], their channels and loads are in stored words.
    pub b: Vec<TileInput>,
    pub rhs: RhsFormat,
    /// Tiles the epilogue reads, loaded once per Task, after the loads of the stream. Each is
    /// `[bm, bn]`, `[1, bn]` if it holds a value per column, such as a bias, or `[1, bm]` if it holds
    /// one per row.
    pub side: Vec<TileInput>,
    /// What the loader reads after the Events and before the tiles, to know where they are.
    pub index_reads: Vec<IndexRead>,
    /// `consumer -> storer` channel.
    ///
    /// If the Tasks are split, `side` and `out` have depth 0: the merge reads and writes those tiles
    /// in HBM, so they need no SMEM pages.
    pub out: Channel,
    /// Maps applied to each element of A before summing it along its row.
    pub row_sums: Vec<ElementwiseFn>,
    /// Inputs: the products, then the row sums, then the side tiles.
    pub epilogue: ElementwiseFn,
    /// Events the loader awaits in its stream loop (`wait = stream_step`).
    pub step_waits: Vec<EventRef>,
    /// Where the tiles of the result go.
    pub store: TileTransfer,
    pub loader: RoleBudget,
    pub consumer: RoleBudget,
    /// `None` if the Tasks are split: the parts have no storer.
    pub storer: Option<RoleBudget>,
}

/// An elementwise function of the left operand.
#[derive(Debug, Clone)]
pub struct LhsMap {
    /// Inputs: an element of the left operand, then the one of each of `factors` in its column.
    pub function: ElementwiseFn,
    /// Tiles `[1, bk]` with a value per column of the left operand, such as the gains of a norm,
    /// loaded once per stream step.
    pub factors: Vec<TileInput>,
}

/// What the pages of the right operands hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhsFormat {
    /// The elements, in the dtype of the left operand.
    Plain,
    /// 32-bit words with 4-bit elements and their scales. See `extract/mxfp4.rs`.
    Mxfp4,
}

impl GemmTask {
    /// Every `loader -> consumer` channel, in SMEM pool order.
    pub fn inputs(&self) -> impl Iterator<Item = &TileInput> {
        let factors = self.lhs_map.iter().flat_map(|map| &map.factors);
        std::iter::once(&self.a)
            .chain(&self.b)
            .chain(&self.side)
            .chain(factors)
    }

    /// Every channel, in SMEM pool order. `out` is last.
    pub fn channels(&self) -> impl Iterator<Item = &Channel> {
        self.inputs().map(|i| &i.channel).chain([&self.out])
    }

    /// The roles with their budgets.
    pub fn role_budgets(&self) -> impl Iterator<Item = (&'static str, RoleBudget)> {
        [
            ("loader", Some(self.loader)),
            ("storer", self.storer),
            ("consumer", Some(self.consumer)),
        ]
        .into_iter()
        .filter_map(|(role, budget)| Some((role, budget?)))
    }

    /// Two mbarriers for every page of every channel.
    pub fn num_page_mbarriers(&self) -> u32 {
        2 * self.channels().map(|c| c.depth).sum::<u32>()
    }

    /// Bytes of SMEM pages one Task needs.
    pub fn page_bytes(&self) -> usize {
        self.channels().map(Channel::total_bytes).sum()
    }
}

/// A FIFO of `depth` SMEM pages between two roles (`mkt.channel`), or no pages at all: see
/// [`GemmTask::out`].
#[derive(Debug, Clone)]
pub struct Channel {
    pub depth: u32,
    /// Shape of the tile that one page holds.
    pub shape: [i64; 2],
    pub dtype: DType,
}

impl Channel {
    pub fn page_bytes(&self) -> usize {
        (self.shape[0] * self.shape[1]) as usize * self.dtype.size_bytes()
    }

    pub fn total_bytes(&self) -> usize {
        self.page_bytes() * self.depth as usize
    }
}

/// A `loader -> consumer` channel and the tile load that fills its pages.
#[derive(Debug, Clone)]
pub struct TileInput {
    pub channel: Channel,
    pub load: TileTransfer,
}

impl TileInput {
    /// Whether all rows of the Task read the same row of this tile, the only one it has.
    pub fn is_per_column(&self) -> bool {
        self.channel.shape[0] == 1 && self.load.offsets[0].is_none() && !self.is_per_row()
    }

    /// Whether the tile has one value for each row of the Task.
    pub fn is_per_row(&self) -> bool {
        self.load.runs_along_rows()
    }
}

/// A copy between an SMEM page and the tile of a buffer. Loads fill out-of-bounds elements with
/// zero.
///
/// Every buffer counts as a matrix: a 1D one has one row, and one with more than two dimensions has
/// a row for each position along all but the last.
#[derive(Debug, Clone)]
pub struct TileTransfer {
    pub buffer: BufferId,
    /// If the buffer is a stack of matrices, the one that the tile is in.
    pub matrix: Option<StackedMatrix>,
    /// First row, within `matrix` if there is one, and first column of the tile: `Some((c, s))` for
    /// `c * s`, or `None` for `0`.
    pub offsets: [Option<(TaskCoord, i64)>; 2],
}

impl TileTransfer {
    /// Whether the last dimension of the buffer is the rows of the result.
    pub fn runs_along_rows(&self) -> bool {
        use TaskCoord::{GridRow, RowQuotient, RowRemainder};
        matches!(
            self.offsets[1],
            Some((GridRow | RowQuotient(_) | RowRemainder(_), _))
        )
    }
}

/// One matrix of a stack `[E, K, N]`, such as the weights of an expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackedMatrix {
    /// Which of [`GemmTask::index_reads`] has its position in the stack.
    pub index_read: usize,
    /// Rows of each matrix.
    pub rows: i64,
}

/// The read of one integer that says where tiles are (`mkt.read_index`).
#[derive(Debug, Clone)]
pub struct IndexRead {
    pub buffer: BufferId,
    /// Which element of the buffer: `Some((c, s))` for `c * s`, or `None` for `0`.
    pub element: Option<(TaskCoord, i64)>,
}

/// A Task without a matrix product. It computes each element of its tile `[bm, bn]` on its own:
///
/// ```text
/// sum_i[m, n] = sum_s  sums_i(summed_*[m, s, n])
/// out[m, n]   = epilogue(sum_*[m, n], inputs_*[m, n])
/// ```
#[derive(Debug, Clone)]
pub struct ElementwiseTask {
    pub grid: [BoundExpr; 2],
    pub bm: i64,
    pub bn: i64,
    /// Length of the axis `s`, or 0 without `sums`.
    pub num_summed: i64,
    /// What the functions in `sums` read.
    pub summed: Vec<ElementInput>,
    pub sums: Vec<ElementwiseFn>,
    /// What only the epilogue reads.
    pub inputs: Vec<ElementInput>,
    /// Inputs: the sums, then `inputs`.
    pub epilogue: ElementwiseFn,
    pub out: BufferId,
}

/// A buffer of which one element belongs to each element of the result, or to each `s`.
#[derive(Debug, Clone)]
pub struct ElementInput {
    pub buffer: BufferId,
    /// What selects the position along each dimension of the buffer.
    pub axes: Vec<ElementAxis>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementAxis {
    Row,
    Column,
    Summed,
}

/// Decode attention over grouped queries, with RoPE, an append to the KV caches and optional
/// normalization of queries and keys (`mkt.decode_attn`).
#[derive(Debug, Clone)]
pub struct AttentionTask {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub config: AttentionConfig,
    pub inputs: AttentionInputs,
    pub out: BufferId,
}

/// What attention reads. It also updates both caches.
#[derive(Debug, Clone)]
pub struct AttentionInputs {
    pub qkv: BufferId,
    pub k_cache: BufferId,
    pub v_cache: BufferId,
    pub cos: BufferId,
    pub sin: BufferId,
    pub pos: BufferId,
    /// Gains of the query norm and of the key norm.
    pub qk_norm: Option<(BufferId, BufferId)>,
    /// An additional score for each query head. See [`common::OptionalInputs`].
    pub sinks: Option<BufferId>,
}

/// Row lookup, as in an embedding (`mkt.gather_rows`).
#[derive(Debug, Clone)]
pub struct GatherTask {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub table: BufferId,
    pub indices: BufferId,
    pub out: BufferId,
}

/// Position of the largest element of each row (`mkt.argmax_rows`).
#[derive(Debug, Clone)]
pub struct ArgmaxTask {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub logits: BufferId,
    pub out: BufferId,
}

/// The `k` largest elements of each row, the largest first, as a softmax over them and as their
/// positions (`mkt.top_k_softmax_rows`).
#[derive(Debug, Clone)]
pub struct TopKSoftmaxTask {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub logits: BufferId,
    /// `[rows, k]`, like `indices`.
    pub probs: BufferId,
    pub indices: BufferId,
}
