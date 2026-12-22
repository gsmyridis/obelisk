//! Target-neutral description of a Stage-B `mkt.graph`, shared by every target.
//!
//! Holds no hardware limits: each target checks a [`MegakernelPlan`] against its own.

use common::{DType, Device, Dim};
use dialect_mkt::{BoundExpr, DimTrigger};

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
    /// Cross-SM `mkt.event_family` declarations.
    pub events: Vec<EventSpec>,
    /// Ordered `mkt.task_family` entries (topological producer -> consumer order).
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
    pub triggers: Vec<DimTrigger>,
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

#[derive(Debug, Clone)]
pub struct TaskSpec {
    pub index: usize,
    pub name: String,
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
    /// Channels: A (`loader->consumer`), B (`loader->consumer`), Out (`consumer->storer`).
    pub ch_a: ChannelSpec,
    pub ch_b: ChannelSpec,
    pub ch_out: ChannelSpec,
    /// Task-level event waits before the K-loop (`wait = task`).
    pub task_waits: Vec<EventSyncSpec>,
    /// Per-step event waits inside `@loader`'s K-loop (`wait = stream_step`).
    pub step_waits: Vec<EventSyncSpec>,
    /// Tile loads in `@loader`'s K-loop.
    pub load_a: TransferSpec,
    pub load_b: TransferSpec,
    /// Epilogue ops in `@consumer` (`tile_cast` + optional `tile_relu`).
    pub apply_relu: bool,
    /// Tile store in `@storer`.
    pub store_out: TransferSpec,
    /// Cross-SM event signals in `@storer` after store wait.
    pub signals: Vec<EventSyncSpec>,
    /// Per-role warp/reg budgets extracted from `mkt.role`.
    pub loader_warps: u32,
    pub loader_regs: u32,
    pub consumer_warps: u32,
    pub consumer_regs: u32,
    pub storer_warps: u32,
    pub storer_regs: u32,
    /// Dynamic SMEM bytes needed by this Task family's 3 channels.
    pub smem_bytes: usize,
}
