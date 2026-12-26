//! Counts that may depend on a symbolic size, and trigger counts, which may not.

use std::fmt;

use common::{Dim, ceil_div};
use dialect_mks::{DimTriggerCount, attributes::keyword_parser};
use pliron::{
    combine::{Parser, attempt, choice, token},
    common_traits::Verify,
    context::Context,
    derive::pliron_attr,
    identifier::Identifier,
    impl_printable_for_display,
    irfmt::parsers::{int_parser, spaced},
    parsable::{Parsable, ParseResult, StateStream},
    result::Result,
    verify_err_noloc,
};

use super::AttrErr;

// =======================================================================
// BoundExpr
// =======================================================================

/// How many Tasks, Events or stream steps there are along one dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BoundExpr {
    /// A constant.
    Static(i64),
    /// `ceil(sym / tile)`: the number of tiles that cover a symbolic size. Printed as
    /// `cdiv(B, 128)`.
    CeilDiv { sym: Identifier, tile: i64 },
}

impl BoundExpr {
    /// The number of tiles of `tile` elements that cover `extent`.
    pub fn tiles_in(extent: &Dim, tile: i64) -> Self {
        match extent {
            Dim::Static(n) => Self::Static(parts(*n, tile)),
            Dim::Symbolic(sym) => Self::CeilDiv {
                sym: sym.clone(),
                tile,
            },
        }
    }

    /// `ceil(self / divisor)`, by the identity `ceil(ceil(x / t) / q) == ceil(x / (t * q))`.
    pub fn ceil_div(&self, divisor: i64) -> Self {
        match self {
            Self::Static(n) => Self::Static(parts(*n, divisor)),
            Self::CeilDiv { sym, tile } => Self::CeilDiv {
                sym: sym.clone(),
                tile: tile.saturating_mul(divisor),
            },
        }
    }

    /// Rule T5: the count, or the tile size it divides by, is positive.
    pub(crate) fn verify_bound(&self) -> Result<()> {
        match self {
            Self::Static(value @ ..=0) => {
                verify_err_noloc!(AttrErr::NonPositiveBound { value: *value })
            }
            Self::CeilDiv { sym, tile } if *tile <= 0 => {
                verify_err_noloc!(AttrErr::NonPositiveCdivTile {
                    sym: sym.to_string(),
                    tile: *tile,
                })
            }
            _ => Ok(()),
        }
    }
}

/// The number of parts of size `part` that cover `whole`.
fn parts(whole: i64, part: i64) -> i64 {
    let count = ceil_div(whole.into(), part.into());
    count
        .try_into()
        .expect("a positive part size gives at most `whole` parts")
}

impl fmt::Display for BoundExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(n) => write!(f, "{n}"),
            Self::CeilDiv { sym, tile } => write!(f, "cdiv({sym}, {tile})"),
        }
    }
}

impl_printable_for_display!(BoundExpr);

impl Parsable for BoundExpr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let ceil_div = keyword_parser("`cdiv`", |word| (word == "cdiv").then_some(()))
            .with(spaced(token('(')))
            .with(Identifier::parser(()))
            .skip(spaced(token(',')))
            .and(spaced(int_parser::<i64>()))
            .skip(spaced(token(')')))
            .map(|(sym, tile)| Self::CeilDiv { sym, tile });
        let constant = int_parser::<i64>().map(Self::Static);
        choice((attempt(ceil_div), constant))
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// GridBoundsAttr (`mkt.bounds`) and TripCountAttr (`mkt.bound`)
// =======================================================================

/// The number of Tasks along each grid axis of an `mkt.tasks`: `mkt.bounds [cdiv(B, 128), 32]`.
#[pliron_attr(name = "mkt.bounds", format = "`[` vec($bounds, CharSpace(`,`)) `]`")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GridBoundsAttr {
    bounds: Vec<BoundExpr>,
}

impl GridBoundsAttr {
    /// Creates the attribute from one bound per grid axis.
    pub fn new(bounds: Vec<BoundExpr>) -> Self {
        Self { bounds }
    }

    /// One bound per grid axis.
    pub fn bounds(&self) -> &[BoundExpr] {
        &self.bounds
    }
}

impl Verify for GridBoundsAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        self.bounds.iter().try_for_each(BoundExpr::verify_bound)
    }
}

/// The number of stream steps of an `mkt.for`: `mkt.bound 64`.
#[pliron_attr(name = "mkt.bound", format = "$bound")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TripCountAttr {
    bound: BoundExpr,
}

impl TripCountAttr {
    /// Creates the attribute.
    pub fn new(bound: BoundExpr) -> Self {
        Self { bound }
    }

    /// The number of stream steps.
    pub fn bound(&self) -> &BoundExpr {
        &self.bound
    }
}

impl Verify for TripCountAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        self.bound.verify_bound()
    }
}

// =======================================================================
// TriggerCountsAttr (`mkt.triggers`)
// =======================================================================

/// How many signals each Event of an `mkt.events` waits for, per dimension of the grid:
/// `mkt.triggers [uniform(1), with_tail(2, 1)]`. An Event fires after the product of its counts.
#[pliron_attr(
    name = "mkt.triggers",
    format = "`[` vec($triggers, CharSpace(`,`)) `]`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TriggerCountsAttr {
    triggers: Vec<DimTriggerCount>,
}

impl TriggerCountsAttr {
    /// Creates the attribute from one count per dimension of the grid.
    pub fn new(triggers: Vec<DimTriggerCount>) -> Self {
        Self { triggers }
    }

    /// One count per dimension of the grid.
    pub fn triggers(&self) -> &[DimTriggerCount] {
        &self.triggers
    }
}

impl Verify for TriggerCountsAttr {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        let mut counts = self.triggers.iter();
        if counts.any(|t| t.interior() == 0 || t.tail() == 0) {
            return verify_err_noloc!(AttrErr::ZeroTriggerCount);
        }
        Ok(())
    }
}
