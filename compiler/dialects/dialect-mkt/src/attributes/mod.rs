//! The `mkt` attributes.
//!
//! Their verifiers check rule T5: every size, count, stride and budget is positive.

use common::{AttentionConfig, Combiner};
use pliron::{
    common_traits::Verify, context::Context, derive::pliron_attr, result::Result, verify_err_noloc,
    verify_error_noloc,
};
use thiserror::Error;

/// `mkt` counts the signals of an Event the way `mks` plans them.
pub use dialect_mks::DimTriggerCount;

mod bounds;
pub use bounds::{BoundExpr, GridBoundsAttr, TriggerCountsAttr, TripCountAttr};

mod coords;
pub use coords::{DimEventCoord, DimTileOffset, EventCoordAttr, TileOffsetAttr};

mod role;
pub use role::{RoleBudget, RoleConfigAttr, RoleKind};

#[cfg(test)]
mod tests;

// =======================================================================
// Errors
// =======================================================================

/// Rule T5 violations in an `mkt` attribute.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttrErr {
    #[error("static bound must be > 0, got {value}")]
    NonPositiveBound { value: i64 },
    #[error("cdiv tile size for symbol `{sym}` must be > 0, got {tile}")]
    NonPositiveCdivTile { sym: String, tile: i64 },
    #[error("event trigger count must be >= 1, got 0")]
    ZeroTriggerCount,
    #[error("tile offset stride must be > 0, got {stride}")]
    NonPositiveStride { stride: i64 },
    #[error("event coordinate divisor must be > 0, got {divisor}")]
    NonPositiveDivisor { divisor: i64 },
    #[error("role `{kind}` must declare warps > 0, got 0")]
    ZeroWarps { kind: RoleKind },
    #[error("role `{kind}` must declare regs > 0, got 0")]
    ZeroRegs { kind: RoleKind },
    #[error("mkt.tile_size must be > 0, got {size}")]
    NonPositiveTileSize { size: i64 },
}

// =======================================================================
// Parameter of graphs: NumInputsAttr (`mkt.num_inputs`)
// =======================================================================

/// How many of the arguments of an `mkt.graph` are inputs: `mkt.num_inputs 3`. The op checks it.
#[pliron_attr(name = "mkt.num_inputs", format = "$count", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NumInputsAttr {
    count: usize,
}

impl NumInputsAttr {
    /// Creates the attribute.
    pub const fn new(count: usize) -> Self {
        Self { count }
    }

    /// The number of inputs.
    pub const fn count(self) -> usize {
        self.count
    }
}

// =======================================================================
// Parameters of tile math: DimsAttr (`mkt.dims`) and CombinerAttr (`mkt.combiner`)
// =======================================================================

/// An ordered list of tile dimensions: `mkt.dims [0]`. The op that carries it says what they mean.
#[pliron_attr(
    name = "mkt.dims",
    format = "`[` vec($dims, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DimsAttr {
    dims: Vec<usize>,
}

impl DimsAttr {
    /// Creates the attribute. The op checks the list.
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// The dimensions, in order.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
}

/// How a reduction combines elements: `mkt.combiner add`.
#[pliron_attr(name = "mkt.combiner", format = "$combiner", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CombinerAttr {
    combiner: Combiner,
}

impl CombinerAttr {
    /// Creates the attribute.
    pub const fn new(combiner: Combiner) -> Self {
        Self { combiner }
    }

    /// The combiner.
    pub const fn combiner(self) -> Combiner {
        self.combiner
    }
}

// =======================================================================
// Parameters of structured ops: TileSizeAttr and AttentionConfigAttr
// =======================================================================

/// How many rows one Task of a structured op handles: `mkt.tile_size 128`.
#[pliron_attr(name = "mkt.tile_size", format = "$size")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileSizeAttr {
    size: i64,
}

impl TileSizeAttr {
    /// Creates the attribute.
    pub const fn new(size: i64) -> Self {
        Self { size }
    }

    /// The number of rows.
    pub const fn size(self) -> i64 {
        self.size
    }
}

impl Verify for TileSizeAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        if self.size <= 0 {
            return verify_err_noloc!(AttrErr::NonPositiveTileSize { size: self.size });
        }
        Ok(())
    }
}

/// The head counts and sizes of an `mkt.decode_attn`.
#[pliron_attr(name = "mkt.attn_config", format = "$config")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionConfigAttr {
    config: AttentionConfig,
}

impl AttentionConfigAttr {
    /// Creates the attribute.
    pub const fn new(config: AttentionConfig) -> Self {
        Self { config }
    }

    /// The head counts and sizes.
    pub const fn config(self) -> AttentionConfig {
        self.config
    }
}

impl Verify for AttentionConfigAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        self.config
            .validate()
            .map_err(|reason| verify_error_noloc!("invalid mkt.attn_config: {reason}"))
    }
}
