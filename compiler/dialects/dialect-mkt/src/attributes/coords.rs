//! How ops turn coordinates into a position: of a tile in a buffer, or of an Event in its grid.
//!
//! Both attributes have one entry per dimension. An entry names a coordinate by its index among
//! the coordinate operands of the op, written `c0`, `c1`, and so on, because an attribute cannot
//! hold an SSA value.

use std::fmt;

use pliron::{
    combine::{self, Parser, attempt, choice, token},
    common_traits::Verify,
    context::Context,
    derive::pliron_attr,
    impl_printable_for_display, input_error,
    irfmt::parsers::{int_parser, location, spaced},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    result::Result,
    verify_err_noloc,
};

use dialect_mks::attributes::keyword_parser;

use super::AttrErr;

// =======================================================================
// Parsing
// =======================================================================

/// Parses `c<index> <operator> <number>` into `Some((index, number))`, or `0` into `None`.
fn coord_term_parser<'a>(
    operator: char,
) -> impl Parser<StateStream<'a>, Output = Option<(usize, i64)>> {
    let coord = keyword_parser("a coordinate `c<index>`", |word| {
        word.strip_prefix('c')?.parse::<usize>().ok()
    });
    let term = coord
        .skip(spaced(token(operator)))
        .and(spaced(int_parser::<i64>()))
        .map(Some);
    let zero = location()
        .and(int_parser::<i64>())
        .then(|(loc, n): (Location, i64)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                let zero = if n == 0 {
                    Ok(None)
                } else {
                    Err(input_error!(
                        loc.clone(),
                        "an entry without a coordinate must be `0`, got `{n}`"
                    ))
                };
                zero.into_parse_result()
            })
        });
    choice((attempt(term), zero))
}

// =======================================================================
// TileOffsetAttr (`mkt.tile_offset`)
// =======================================================================

/// Where a tile starts along one buffer dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimTileOffset {
    /// At element `coordinate * stride`. The tile is `stride` elements wide. Printed as `c0 * 128`.
    Scaled { arg_idx: usize, stride: i64 },
    /// At element `coordinate` of a dimension that the tile does not have. Printed as `c0`.
    Index { arg_idx: usize },
    /// At element 0 of a dimension of size 1, which the tile does not have.
    Zero,
    /// At element 0, and the tile is as wide as the buffer.
    All,
}

impl fmt::Display for DimTileOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scaled { arg_idx, stride } => write!(f, "c{arg_idx} * {stride}"),
            Self::Index { arg_idx } => write!(f, "c{arg_idx}"),
            Self::Zero => write!(f, "0"),
            Self::All => write!(f, "all"),
        }
    }
}

impl_printable_for_display!(DimTileOffset);

impl Parsable for DimTileOffset {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let term = coord_term_parser('*').map(|term| match term {
            Some((arg_idx, stride)) => Self::Scaled { arg_idx, stride },
            None => Self::Zero,
        });
        let word = keyword_parser("a coordinate `c<index>` or `all`", |word| match word {
            "all" => Some(Self::All),
            _ => {
                let arg_idx = word.strip_prefix('c')?.parse().ok()?;
                Some(Self::Index { arg_idx })
            }
        });
        choice((attempt(term), word))
            .parse_stream(state_stream)
            .into()
    }
}

/// Where a tile starts in an HBM buffer: `mkt.tile_offset [c0 * 128, c1 * 64]`.
#[pliron_attr(
    name = "mkt.tile_offset",
    format = "`[` vec($entries, CharSpace(`,`)) `]`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileOffsetAttr {
    entries: Vec<DimTileOffset>,
}

impl TileOffsetAttr {
    /// Creates the attribute from one entry per buffer dimension.
    pub fn new(entries: Vec<DimTileOffset>) -> Self {
        Self { entries }
    }

    /// One entry per buffer dimension.
    pub fn entries(&self) -> &[DimTileOffset] {
        &self.entries
    }
}

impl Verify for TileOffsetAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        for &entry in &self.entries {
            if let DimTileOffset::Scaled { stride, .. } = entry
                && stride <= 0
            {
                return verify_err_noloc!(AttrErr::NonPositiveStride { stride });
            }
        }
        Ok(())
    }
}

// =======================================================================
// EventCoordAttr (`mkt.event_coord`)
// =======================================================================

/// Which Event to signal or wait for, along one dimension of the grid of Events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimEventCoord {
    /// Event `coordinate / divisor`, rounded down: `divisor` tiles in a row share one Event.
    /// Printed as `c0 / 2`.
    Div { arg_idx: usize, divisor: i64 },
    /// Event 0. The grid has one Event along this dimension.
    Zero,
}

impl fmt::Display for DimEventCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Div { arg_idx, divisor } => write!(f, "c{arg_idx} / {divisor}"),
            Self::Zero => write!(f, "0"),
        }
    }
}

impl_printable_for_display!(DimEventCoord);

impl Parsable for DimEventCoord {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        coord_term_parser('/')
            .map(|term| match term {
                Some((arg_idx, divisor)) => Self::Div { arg_idx, divisor },
                None => Self::Zero,
            })
            .parse_stream(state_stream)
            .into()
    }
}

/// Which Event of a grid to signal or wait for: `mkt.event_coord [c0 / 1, c1 / 2]`.
#[pliron_attr(
    name = "mkt.event_coord",
    format = "`[` vec($entries, CharSpace(`,`)) `]`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EventCoordAttr {
    entries: Vec<DimEventCoord>,
}

impl EventCoordAttr {
    /// Creates the attribute from one entry per dimension of the grid of Events.
    pub fn new(entries: Vec<DimEventCoord>) -> Self {
        Self { entries }
    }

    /// One entry per dimension of the grid of Events.
    pub fn entries(&self) -> &[DimEventCoord] {
        &self.entries
    }
}

impl Verify for EventCoordAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        for &entry in &self.entries {
            if let DimEventCoord::Div { divisor, .. } = entry
                && divisor <= 0
            {
                return verify_err_noloc!(AttrErr::NonPositiveDivisor { divisor });
            }
        }
        Ok(())
    }
}
