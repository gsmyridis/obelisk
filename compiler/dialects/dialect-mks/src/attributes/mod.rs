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

// =======================================================================
// ScheduleAttr (`mks.schedule`)
// =======================================================================

/// The schedule of one `mkf.kernel` or structured op.
///
/// ```text
/// mks.schedule <
///   grid   = [d0: 256, d1: 256],
///   stream = [d2: 64],
///   wait   = { in 0: stream_step }
/// >
/// ```
///
/// - `grid` is ordered: entry `i` is coordinate `i` of the Task grid.
/// - `stream` is ordered from the outermost to the innermost axis that a Task walks through.
/// - `wait` is optional. It names operands by index, because a Pliron attribute cannot hold an
///   SSA value.
#[pliron_attr(name = "mks.schedule")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScheduleAttr {
    grid: Vec<AxisTile>,
    stream: Vec<AxisTile>,
    wait: BTreeMap<usize, WaitGranularity>,
}

impl ScheduleAttr {
    /// Creates a schedule without the optional `wait` clause.
    pub fn new(grid: Vec<AxisTile>, stream: Vec<AxisTile>) -> Self {
        Self {
            grid,
            stream,
            wait: BTreeMap::new(),
        }
    }

    /// Sets when operand `operand_idx` is awaited.
    pub fn with_wait(mut self, operand_idx: usize, granularity: WaitGranularity) -> Self {
        self.wait.insert(operand_idx, granularity);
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
    pub fn grid_axes(&self) -> AxisSet {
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

    /// The operands that the `wait` clause names.
    pub fn wait_overrides(&self) -> &BTreeMap<usize, WaitGranularity> {
        &self.wait
    }

    /// When operand `operand_idx` is awaited, whether or not the `wait` clause names it.
    pub fn wait_granularity(&self, operand_idx: usize) -> WaitGranularity {
        self.wait.get(&operand_idx).copied().unwrap_or_default()
    }
}

impl Verify for ScheduleAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let mut grid_axes = AxisSet::EMPTY;
        for &AxisTile { axis, tile_size } in &self.grid {
            verify_entry(&mut grid_axes, "grid", axis, tile_size)?;
        }

        let mut stream_axes = AxisSet::EMPTY;
        for &AxisTile { axis, tile_size } in &self.stream {
            verify_entry(&mut stream_axes, "stream", axis, tile_size)?;
            if grid_axes.contains(axis) {
                return verify_err_noloc!(ScheduleAttrErr::AxisInBothGridAndStream { axis });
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
