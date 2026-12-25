//! Target-neutral description of a Stage-B `mkt.graph`, shared by every target.
//!
//! Holds no hardware limits: each target checks a [`MegakernelPlan`] against its own.

use common::{AttnConfig, DType, Device, Dim};
use dialect_mkt::{BoundExpr, DimTriggerCount};

/// Everything a target needs to emit one verified Stage-B `mkt.graph`.
#[derive(Debug, Clone)]
pub struct MegakernelPlan {
    pub graph_name: String,
    /// Sorted symbolic dimension names (e.g. `["B"]`) passed at runtime to the launcher.
    pub sym_dims: Vec<String>,
    /// External `mkt.gbuffer` arguments of `mkt.graph` (inputs + outputs in declaration order).
    pub external_bufs: Vec<BufSpec>,
    /// Internal `mkt.alloca` intermediate buffers allocated by the host launcher.
    pub alloc_bufs: Vec<BufSpec>,
    /// Cross-SM `mkt.events` declarations.
    pub events: Vec<EventSpec>,
    /// Ordered `mkt.tasks` entries (topological producer -> consumer order).
    pub tasks: Vec<TaskSpec>,
}

#[derive(Debug, Clone)]
pub struct BufSpec {
    pub id: usize,
    pub name: String,
    pub is_external: bool,
    pub shape: Vec<Dim>,
    pub dtype: DType,
    pub device: Device,
}

#[derive(Debug, Clone)]
pub struct EventSpec {
    pub id: usize,
    pub name: String,
    pub bounds: Vec<BoundExpr>,
    pub triggers: Vec<DimTriggerCount>,
}

/// Which buffer (`external` or `alloc`) a Task operand references.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufRef {
    External(usize),
    Alloc(usize),
}

#[derive(Debug, Clone)]
pub struct ChannelSpec {
    pub depth: u32,
    pub shape: [i64; 2],
    pub dtype: DType,
}

impl ChannelSpec {
    pub fn page_elems(&self) -> usize {
        (self.shape[0] * self.shape[1]) as usize
    }

    pub fn page_bytes(&self) -> usize {
        self.page_elems() * self.dtype.size_bytes()
    }

    pub fn total_bytes(&self) -> usize {
        self.page_bytes() * (self.depth as usize)
    }
}

/// Which coordinate a `TileOffsetEntry` or `EventCoordEntry` binds to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordSource {
    /// Grid coordinate index (`0` -> `ti`, `1` -> `tj`).
    Grid(usize),
    /// Loop induction variable `k`.
    StreamStep,
}

#[derive(Debug, Clone)]
pub struct EventSyncSpec {
    pub event_id: usize,
    /// One entry per Event dimension: `Some((source, divisor))` or `None` (`WholeDim / 0`).
    pub coord_map: Vec<Option<(CoordSource, i64)>>,
}

/// One tile copy between a buffer and an SMEM page. Loads fill out-of-bounds elements
/// with zero.
#[derive(Debug, Clone)]
pub struct TransferSpec {
    pub buf: BufRef,
    /// One entry per 2D buffer dim: `Some((source, stride))` or `None` (`Zero`).
    pub offsets: [Option<(CoordSource, i64)>; 2],
    pub shape: [i64; 2],
    pub dtype: DType,
}

/// A `loader -> consumer` channel and the tile load that fills its pages.
#[derive(Debug, Clone)]
pub struct InputSpec {
    pub channel: ChannelSpec,
    pub load: TransferSpec,
}

/// Index of an expression within its [`ScalarProgram`].
pub type ExprId = usize;

/// One elementwise op, applied to a single element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarKind {
    /// Parameter `i` of the program.
    Input(usize),
    Const(f64),
    /// Rounds to the expression's own dtype.
    Cast(ExprId),
    Relu(ExprId),
    Silu(ExprId),
    Rsqrt(ExprId),
    Add(ExprId, ExprId),
    Mul(ExprId, ExprId),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarExpr {
    pub kind: ScalarKind,
    /// The result is rounded to this dtype, so a chain of `bf16` ops rounds after each one.
    pub dtype: DType,
}

/// Elementwise tile math as a function of one element: `result = f(input_0, input_1, ...)`.
///
/// Broadcasts disappear here: a value per row is an input that does not change along the row.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarProgram {
    /// Topologically ordered: an expression only refers to earlier ones.
    pub exprs: Vec<ScalarExpr>,
    pub result: ExprId,
}

impl ScalarProgram {
    pub fn result_dtype(&self) -> DType {
        self.exprs[self.result].dtype
    }
}

/// One GEMM Task family (Stage B warp-specialized). Its consumer computes, for a tile
/// `[BM, BN]` streamed over `k`:
///
/// ```text
/// product_i[m, n] = sum_k  A_k @ B_i_k
/// row_sum_j[m]    = sum_k,c  row_sums_j(A_k[m, c])
/// out[m, n]       = epilogue(product_*[m, n], row_sum_*[m], side_*[m, n])
/// ```
#[derive(Debug, Clone)]
pub struct GemmTaskSpec {
    /// 2D grid bounds `[grid_m, grid_n]`.
    pub grid: [BoundExpr; 2],
    /// K-loop trip count (`mkt.for` bound).
    pub k_bound: BoundExpr,
    /// Tile dimensions `[BM, BN, BK]`.
    pub bm: i64,
    pub bn: i64,
    pub bk: i64,
    pub in_dtype: DType,
    pub accum_dtype: DType,
    pub out_dtype: DType,
    /// Left operand `[BM, BK]` of every product, loaded once per stream step.
    pub a: InputSpec,
    /// Right operands `[BK, BN]`, one per product, loaded once per stream step.
    pub b: Vec<InputSpec>,
    /// Tiles `[BM, BN]` the epilogue reads, loaded once before the stream starts.
    pub side: Vec<InputSpec>,
    /// `consumer -> storer` channel.
    pub ch_out: ChannelSpec,
    /// Maps applied to each element of A before summing it along its row.
    pub row_sums: Vec<ScalarProgram>,
    /// Inputs: the products, then the row sums, then the side tiles.
    pub epilogue: ScalarProgram,
    /// Per-step event waits inside `@loader`'s K-loop (`wait = stream_step`).
    pub step_waits: Vec<EventSyncSpec>,
    /// Tile store in `@storer`.
    pub store_out: TransferSpec,
    /// Per-role warp/reg budgets extracted from `mkt.role`.
    pub loader_warps: u32,
    pub loader_regs: u32,
    pub consumer_warps: u32,
    pub consumer_regs: u32,
    pub storer_warps: u32,
    pub storer_regs: u32,
}

impl GemmTaskSpec {
    /// Every `loader -> consumer` channel, in SMEM pool order.
    pub fn inputs(&self) -> impl Iterator<Item = &InputSpec> {
        std::iter::once(&self.a).chain(&self.b).chain(&self.side)
    }

    pub fn channels(&self) -> impl Iterator<Item = &ChannelSpec> {
        self.inputs().map(|i| &i.channel).chain([&self.ch_out])
    }

    /// Bytes of SMEM pages this GEMM Task family needs.
    pub fn page_bytes(&self) -> usize {
        self.channels().map(ChannelSpec::total_bytes).sum()
    }
}

/// Row-gather / embedding lookup task (`mkt.gather_rows`).
#[derive(Debug, Clone)]
pub struct GatherTaskSpec {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub table: BufRef,
    pub indices: BufRef,
    pub out: BufRef,
}

/// Grouped-query decode attention task with RoPE, KV-cache append, and optional QK-Norm
/// (`mkt.decode_attn`).
#[derive(Debug, Clone)]
pub struct AttentionTaskSpec {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub config: AttnConfig,
    pub qkv: BufRef,
    pub k_cache: BufRef,
    pub v_cache: BufRef,
    pub cos: BufRef,
    pub sin: BufRef,
    pub pos: BufRef,
    pub out: BufRef,
    pub qk_norm: Option<(BufRef, BufRef)>,
}

/// Row-wise argmax task (`mkt.argmax_rows`).
#[derive(Debug, Clone)]
pub struct ArgmaxTaskSpec {
    pub grid_m: BoundExpr,
    pub tile_m: i64,
    pub logits: BufRef,
    pub out: BufRef,
}

#[derive(Debug, Clone)]
pub enum TaskKind {
    Gemm(Box<GemmTaskSpec>),
    Gather(GatherTaskSpec),
    Attention(AttentionTaskSpec),
    Argmax(ArgmaxTaskSpec),
}

/// One Task family in the megakernel (either Stage-B warp-specialized GEMM or a
/// structured Stage-A op).
#[derive(Debug, Clone)]
pub struct TaskSpec {
    pub index: usize,
    pub name: String,
    /// Task-level event waits before the task runs (`wait = task`).
    pub task_waits: Vec<EventSyncSpec>,
    /// Cross-SM event signals after the task's writes reach memory.
    pub signals: Vec<EventSyncSpec>,
    pub kind: TaskKind,
}

impl TaskSpec {
    /// Buffer written by this Task family.
    pub fn out_buf(&self) -> BufRef {
        match &self.kind {
            TaskKind::Gemm(g) => g.store_out.buf,
            TaskKind::Gather(g) => g.out,
            TaskKind::Attention(a) => a.out,
            TaskKind::Argmax(a) => a.out,
        }
    }

    pub fn as_gemm(&self) -> Option<&GemmTaskSpec> {
        match &self.kind {
            TaskKind::Gemm(g) => Some(g),
            _ => None,
        }
    }
}
