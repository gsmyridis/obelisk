//! The `mks.schedule` attribute: how one kernel's axes are cut into tiles, and at what
//! granularity its operands are awaited.
//!
//! This file defines the attribute and the rules it can check on its own. `syntax` prints and
//! parses it, and `attach` stores it on an op. Rules that need the op or the graph around it live
//! in [`verify`](crate::verify).

use std::collections::BTreeMap;

use dialect_mkf::axis::{AxisId, AxisSet};
use pliron::{
    common_traits::Verify, context::Context, derive::pliron_attr, result::Result, verify_err_noloc,
};
use thiserror::Error;

mod attach;
pub use attach::{ATTR_KEY_SCHEDULE, op_schedule, remove_op_schedule, set_op_schedule};

mod syntax;
pub use syntax::keyword_parser;

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Violations that a [`ScheduleAttr`] shows by itself, without its op.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleAttrErr {
    #[error("tile size for axis `{axis}` must be > 0, got {tile}")]
    NonPositiveTile { axis: AxisId, tile: i64 },
    #[error("duplicate axis `{axis}` in schedule `{clause}`")]
    DuplicateAxis { axis: AxisId, clause: &'static str },
    #[error("axis `{axis}` appears in both schedule `grid` and `stream`")]
    AxisInBothGridAndStream { axis: AxisId },
    #[error("cluster size for axis `{axis}` must be > 0, got {size}")]
    NonPositiveClusterSize { axis: AxisId, size: i64 },
    #[error("cluster axis `{axis}` must appear in schedule `grid`")]
    ClusterAxisNotInGrid { axis: AxisId },
    #[error(
        "grid tile size {tile} for axis `{axis}` is not divisible by cluster size {cluster_size}"
    )]
    GridTileNotDivisibleByCluster {
        axis: AxisId,
        tile: i64,
        cluster_size: i64,
    },
}

// =======================================================================
// Schedule Entries
// =======================================================================

/// One entry of `grid` or `stream`: an axis and its tile size in elements, e.g. `d0: 128`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisTile {
    pub axis: AxisId,
    pub tile_size: i64,
}

impl AxisTile {
    /// Creates the entry `axis: tile_size`. [`ScheduleAttr`] rejects sizes that are not positive.
    pub const fn new(axis: AxisId, tile_size: i64) -> Self {
        Self { axis, tile_size }
    }
}

/// One entry of `cluster`: how many cooperating SMs split a grid tile along an axis, e.g. `d0: 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisCluster {
    pub axis: AxisId,
    pub size: i64,
}

impl AxisCluster {
    /// Creates the entry `axis: size`. [`ScheduleAttr`] rejects sizes that are not positive.
    pub const fn new(axis: AxisId, size: i64) -> Self {
        Self { axis, size }
    }
}

/// Whether an axis is cut in space (`grid`) or in time (`stream`), with its tile size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AxisPlacement {
    /// Each Task gets one tile.
    Grid { tile: i64 },
    /// Every Task walks through all tiles, one per stream step.
    Stream { tile: i64 },
}

impl AxisPlacement {
    /// The tile size in elements, wherever the axis is placed.
    pub const fn tile(self) -> i64 {
        match self {
            Self::Grid { tile } | Self::Stream { tile } => tile,
        }
    }
}

/// When a Task waits for a gated operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WaitGranularity {
    /// Once, before the Task reads anything, for all it will read of the operand.
    #[default]
    Task,
    /// Before each stream step, for the tile that this step reads.
    StreamStep,
}

impl WaitGranularity {
    const ALL: [Self; 2] = [Self::Task, Self::StreamStep];

    /// The word for this granularity in the textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Task => "task",
            Self::StreamStep => "stream_step",
        }
    }
}

/// How an operand that several passes read gets from one pass to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReusePolicy {
    /// Load it again in each pass. Costs HBM bandwidth.
    Reload,
    /// Keep all of it in SMEM between passes. Costs SMEM.
    Retain,
}

impl ReusePolicy {
    const ALL: [Self; 2] = [Self::Reload, Self::Retain];

    /// The word for this policy in the textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Reload => "reload",
            Self::Retain => "retain",
        }
    }
}

// =======================================================================
// ScheduleAttr (`mks.schedule`)
// =======================================================================

/// The schedule of one `mkf.kernel` or structured op.
///
/// ```text
/// mks.schedule <
///   grid    = [d0: 256, d1: 256],
///   cluster = [d0: 2],
///   stream  = [d2: 64],
///   wait    = { in 0: stream_step },
///   reuse   = { in 0: reload }
/// >
/// ```
///
/// - `grid` is ordered: entry `i` is coordinate `i` of the Task grid.
/// - `cluster` is optional. An axis it leaves out is not split between SMs.
/// - `stream` is ordered from the outermost to the innermost axis that a Task walks through.
/// - `wait` and `reuse` are optional. They name operands by index, because a Pliron attribute
///   cannot hold an SSA value.
#[pliron_attr(name = "mks.schedule")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScheduleAttr {
    grid: Vec<AxisTile>,
    cluster: Vec<AxisCluster>,
    stream: Vec<AxisTile>,
    wait: BTreeMap<usize, WaitGranularity>,
    reuse: BTreeMap<usize, ReusePolicy>,
}

impl ScheduleAttr {
    /// Creates a schedule without the optional `cluster`, `wait` and `reuse` clauses.
    pub fn new(grid: Vec<AxisTile>, stream: Vec<AxisTile>) -> Self {
        Self {
            grid,
            cluster: Vec::new(),
            stream,
            wait: BTreeMap::new(),
            reuse: BTreeMap::new(),
        }
    }

    /// Replaces the `cluster` clause.
    pub fn with_cluster(mut self, cluster: Vec<AxisCluster>) -> Self {
        self.cluster = cluster;
        self
    }

    /// Sets when operand `operand_idx` is awaited.
    pub fn with_wait(mut self, operand_idx: usize, granularity: WaitGranularity) -> Self {
        self.wait.insert(operand_idx, granularity);
        self
    }

    /// Sets how operand `operand_idx` gets from one pass to the next.
    pub fn with_reuse(mut self, operand_idx: usize, policy: ReusePolicy) -> Self {
        self.reuse.insert(operand_idx, policy);
        self
    }

    /// The axes split between Tasks, in the order of the Task grid coordinates.
    pub fn grid(&self) -> &[AxisTile] {
        &self.grid
    }

    /// The axes each Task walks through, outermost first.
    pub fn stream(&self) -> &[AxisTile] {
        &self.stream
    }

    /// The axes of [`grid`](Self::grid) as a set.
    pub fn grid_tiles(&self) -> AxisSet {
        AxisSet::from_axes(self.grid.iter().map(|t| &t.axis))
    }

    /// The axes of [`stream`](Self::stream) as a set.
    pub fn stream_axes(&self) -> AxisSet {
        AxisSet::from_axes(self.stream.iter().map(|t| &t.axis))
    }

    /// Whether `axis` is a grid or a stream axis, or `None` if the schedule does not have it.
    pub fn placement(&self, axis: AxisId) -> Option<AxisPlacement> {
        let tile_in = |entries: &[AxisTile]| {
            let entry = entries.iter().find(|e| e.axis == axis)?;
            Some(entry.tile_size)
        };
        tile_in(&self.grid)
            .map(|tile| AxisPlacement::Grid { tile })
            .or_else(|| tile_in(&self.stream).map(|tile| AxisPlacement::Stream { tile }))
    }

    /// Whether more than one SM cooperates on a Task.
    pub fn has_nontrivial_cluster(&self) -> bool {
        self.cluster.iter().any(|c| c.size > 1)
    }

    /// The operands that the `wait` clause names.
    pub fn wait_overrides(&self) -> &BTreeMap<usize, WaitGranularity> {
        &self.wait
    }

    /// When operand `operand_idx` is awaited, whether or not the `wait` clause names it.
    pub fn wait_granularity(&self, operand_idx: usize) -> WaitGranularity {
        self.wait.get(&operand_idx).copied().unwrap_or_default()
    }

    /// The operands that the `reuse` clause names.
    pub fn reuse_policies(&self) -> &BTreeMap<usize, ReusePolicy> {
        &self.reuse
    }
}

impl Verify for ScheduleAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let mut grid_tiles = AxisSet::EMPTY;
        for &AxisTile { axis, tile_size } in &self.grid {
            verify_entry(&mut grid_tiles, "grid", axis, tile_size)?;
        }

        let mut stream_axes = AxisSet::EMPTY;
        for &AxisTile { axis, tile_size } in &self.stream {
            verify_entry(&mut stream_axes, "stream", axis, tile_size)?;
            if grid_tiles.contains(axis) {
                return verify_err_noloc!(ScheduleAttrErr::AxisInBothGridAndStream { axis });
            }
        }

        let mut cluster_axes = AxisSet::EMPTY;
        for &AxisCluster { axis, size } in &self.cluster {
            if size <= 0 {
                return verify_err_noloc!(ScheduleAttrErr::NonPositiveClusterSize { axis, size });
            }
            if !cluster_axes.insert(axis) {
                return verify_err_noloc!(ScheduleAttrErr::DuplicateAxis {
                    axis,
                    clause: "cluster",
                });
            }
            let Some(AxisPlacement::Grid { tile }) = self.placement(axis) else {
                return verify_err_noloc!(ScheduleAttrErr::ClusterAxisNotInGrid { axis });
            };
            if tile % size != 0 {
                return verify_err_noloc!(ScheduleAttrErr::GridTileNotDivisibleByCluster {
                    axis,
                    tile,
                    cluster_size: size,
                });
            }
        }

        Ok(())
    }
}

/// Checks one entry of `grid` or `stream` and adds its axis to `seen`.
fn verify_entry(seen: &mut AxisSet, clause: &'static str, axis: AxisId, tile: i64) -> Result<()> {
    if tile <= 0 {
        return verify_err_noloc!(ScheduleAttrErr::NonPositiveTile { axis, tile });
    }
    if !seen.insert(axis) {
        return verify_err_noloc!(ScheduleAttrErr::DuplicateAxis { axis, clause });
    }
    Ok(())
}
