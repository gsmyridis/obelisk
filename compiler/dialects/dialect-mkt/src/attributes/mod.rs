//! The `mkt` attributes.
//!
//! Their verifiers check rule T5: every size, count, stride and budget is positive.

use std::fmt;

use common::{AttentionConfig, Combiner};
use dialect_mks::attributes::keyword_parser;
use pliron::{
    combine::Parser,
    common_traits::Verify,
    context::Context,
    derive::pliron_attr,
    impl_printable_for_display,
    parsable::{Parsable, ParseResult, StateStream},
    result::Result,
    verify_err_noloc, verify_error_noloc,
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
// Parameter of loads: PadFillAttr (`mkt.pad`)
// =======================================================================

/// What a load puts into the part of a tile that lies outside of the tensor, which happens in the
/// last tile of a padded axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadFill {
    /// Zeros, which a sum ignores.
    Zero,
    /// Negative infinity, which a maximum ignores.
    NegInf,
    /// Anything. Nothing may depend on it.
    Undef,
}

impl PadFill {
    const ALL: [Self; 3] = [Self::Zero, Self::NegInf, Self::Undef];

    /// The word for this fill in the textual IR.
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::NegInf => "neg_inf",
            Self::Undef => "undef",
        }
    }
}

impl fmt::Display for PadFill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

impl_printable_for_display!(PadFill);

impl Parsable for PadFill {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        keyword_parser("`zero`, `neg_inf` or `undef`", |word| {
            Self::ALL.into_iter().find(|fill| fill.keyword() == word)
        })
        .parse_stream(state_stream)
        .into()
    }
}

/// How a load fills the padding: `mkt.pad zero`.
#[pliron_attr(name = "mkt.pad", format = "$fill", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PadFillAttr {
    fill: PadFill,
}

impl PadFillAttr {
    /// Creates the attribute.
    pub const fn new(fill: PadFill) -> Self {
        Self { fill }
    }

    /// The fill.
    pub const fn fill(self) -> PadFill {
        self.fill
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
