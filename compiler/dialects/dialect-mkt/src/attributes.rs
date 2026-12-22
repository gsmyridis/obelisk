//! MKT (`mktgraph`) dialect attributes: parametric bounds, trigger counts,
//! structured tile offsets, Event coordinate maps, OOB fill policies, and
//! role resource budgets.

use std::fmt;

use dialect_mks::DimTriggerFactor;
use pliron::{
    combine::{self, Parser, attempt, choice, token},
    common_traits::Verify,
    context::Context,
    derive::pliron_attr,
    identifier::Identifier,
    impl_printable_for_display, input_error,
    irfmt::parsers::{int_parser, location, spaced},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    verify_err_noloc,
};
use thiserror::Error;

// =======================================================================
// Errors
// =======================================================================

/// Errors returned by `dialect-mkt` attribute verifiers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MktAttrVerifyErr {
    #[error("static bound must be > 0, got {value}")]
    NonPositiveBound { value: i64 },
    #[error("cdiv tile size for symbol `{sym}` must be > 0, got {tile}")]
    NonPositiveCdivTile { sym: String, tile: i64 },
    #[error("event trigger count must be >= 1, got {value}")]
    ZeroTriggerCount { value: u64 },
    #[error("tile offset stride must be > 0, got {stride}")]
    NonPositiveStride { stride: i64 },
    #[error("event coordinate divisor must be > 0, got {divisor}")]
    NonPositiveDivisor { divisor: i64 },
    #[error("role `{kind}` must declare warps > 0, got 0")]
    ZeroWarps { kind: RoleKind },
    #[error("role `{kind}` must declare regs > 0, got 0")]
    ZeroRegs { kind: RoleKind },
}

// =======================================================================
// BoundExpr & BoundsAttr / BoundAttr
// =======================================================================

/// Parametric upper bound for a Task grid axis, Event family dimension, or
/// `mkt.for` stream loop trip count.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BoundExpr {
    /// Known positive integer count (e.g. `32` or `64`).
    Static(i64),
    /// Symbolic ceiling division `ceil(sym / tile)` (e.g. `cdiv(B, 128)`).
    CdivSym { sym: Identifier, tile: i64 },
}

impl BoundExpr {
    /// Creates a [`BoundExpr::CdivSym`] from a symbol name and tile size.
    pub fn cdiv_sym(sym: impl Into<String>, tile: i64) -> Self {
        Self::CdivSym {
            sym: Identifier::try_from(sym.into()).expect("valid symbol identifier"),
            tile,
        }
    }

    /// Verifies that the static bound or tile divisor is strictly positive.
    pub fn verify_bound(&self) -> pliron::result::Result<()> {
        match self {
            Self::Static(n) if *n <= 0 => {
                verify_err_noloc!(MktAttrVerifyErr::NonPositiveBound { value: *n })
            }
            Self::CdivSym { sym, tile } if *tile <= 0 => {
                verify_err_noloc!(MktAttrVerifyErr::NonPositiveCdivTile {
                    sym: sym.to_string(),
                    tile: *tile,
                })
            }
            _ => Ok(()),
        }
    }
}

impl fmt::Display for BoundExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(n) => write!(f, "{n}"),
            Self::CdivSym { sym, tile } => write!(f, "cdiv({sym}, {tile})"),
        }
    }
}

impl_printable_for_display!(BoundExpr);

impl Parsable for BoundExpr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let cdiv_p = attempt(
            location()
                .and(Identifier::parser(()))
                .then(|(loc, kw): (Location, Identifier)| {
                    combine::parser(move |_: &mut StateStream<'a>| {
                        if kw.as_ref() == "cdiv" {
                            Ok(()).into_parse_result()
                        } else {
                            Err(input_error!(loc.clone(), "expected `cdiv`")).into_parse_result()
                        }
                    })
                })
                .with(spaced(token('(')))
                .with(Identifier::parser(()))
                .skip(spaced(token(',')))
                .and(spaced(int_parser::<i64>()))
                .skip(spaced(token(')')))
                .map(|(sym, tile)| Self::CdivSym { sym, tile }),
        );

        let static_p = int_parser::<i64>().map(Self::Static);

        choice((cdiv_p, static_p)).parse_stream(state_stream).into()
    }
}

/// Vector of [`BoundExpr`]s (e.g. `mkt.bounds <[cdiv(B, 128), 32]>`).
#[pliron_attr(
    name = "mkt.bounds",
    format = "`<` `[` vec($bounds, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BoundsAttr {
    bounds: Vec<BoundExpr>,
}

impl BoundsAttr {
    pub fn new(bounds: Vec<BoundExpr>) -> Self {
        Self { bounds }
    }

    pub fn bounds(&self) -> &[BoundExpr] {
        &self.bounds
    }
}

impl Verify for BoundsAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        for b in &self.bounds {
            b.verify_bound()?;
        }
        Ok(())
    }
}

/// Single [`BoundExpr`] attribute (e.g. `mkt.bound <64>` for `mkt.for`).
#[pliron_attr(name = "mkt.bound", format = "`<` $bound `>`")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BoundAttr {
    bound: BoundExpr,
}

impl BoundAttr {
    pub fn new(bound: BoundExpr) -> Self {
        Self { bound }
    }

    pub fn bound(&self) -> &BoundExpr {
        &self.bound
    }
}

impl Verify for BoundAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        self.bound.verify_bound()
    }
}

// =======================================================================
// DimTrigger & EventTriggerAttr
// =======================================================================

/// Per-dimension compile-time constant Event trigger factor, mirroring
/// [`dialect_mks::DimTriggerFactor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimTrigger {
    Uniform(u64),
    WithTail { interior: u64, tail: u64 },
}

impl DimTrigger {
    pub fn from_mks(f: DimTriggerFactor) -> Self {
        match f {
            DimTriggerFactor::Uniform(n) => Self::Uniform(n),
            DimTriggerFactor::WithTail { interior, tail } => Self::WithTail { interior, tail },
        }
    }

    pub const fn interior(self) -> u64 {
        match self {
            Self::Uniform(n) | Self::WithTail { interior: n, .. } => n,
        }
    }

    pub const fn tail(self) -> u64 {
        match self {
            Self::Uniform(n) => n,
            Self::WithTail { tail, .. } => tail,
        }
    }

    pub fn verify_trigger(self) -> pliron::result::Result<()> {
        match self {
            Self::Uniform(0) => verify_err_noloc!(MktAttrVerifyErr::ZeroTriggerCount { value: 0 }),
            Self::WithTail { interior: 0, .. } | Self::WithTail { tail: 0, .. } => {
                verify_err_noloc!(MktAttrVerifyErr::ZeroTriggerCount { value: 0 })
            }
            _ => Ok(()),
        }
    }
}

impl fmt::Display for DimTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uniform(n) => write!(f, "uniform({n})"),
            Self::WithTail { interior, tail } => write!(f, "with_tail({interior}, {tail})"),
        }
    }
}

impl_printable_for_display!(DimTrigger);

impl Parsable for DimTrigger {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let uniform_p = attempt(
            location()
                .and(Identifier::parser(()))
                .then(|(loc, kw): (Location, Identifier)| {
                    combine::parser(move |_: &mut StateStream<'a>| {
                        if kw.as_ref() == "uniform" {
                            Ok(()).into_parse_result()
                        } else {
                            Err(input_error!(loc.clone(), "expected `uniform`")).into_parse_result()
                        }
                    })
                })
                .with(spaced(token('(')))
                .with(spaced(int_parser::<u64>()))
                .skip(spaced(token(')')))
                .map(Self::Uniform),
        );

        let with_tail_p = location()
            .and(Identifier::parser(()))
            .then(|(loc, kw): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    if kw.as_ref() == "with_tail" {
                        Ok(()).into_parse_result()
                    } else {
                        Err(input_error!(
                            loc.clone(),
                            "expected `uniform` or `with_tail`, got `{kw}`"
                        ))
                        .into_parse_result()
                    }
                })
            })
            .with(spaced(token('(')))
            .with(spaced(int_parser::<u64>()))
            .skip(spaced(token(',')))
            .and(spaced(int_parser::<u64>()))
            .skip(spaced(token(')')))
            .map(|(interior, tail)| Self::WithTail { interior, tail });

        choice((uniform_p, with_tail_p))
            .parse_stream(state_stream)
            .into()
    }
}

/// Per-dimension Event trigger counts for an `mkt.event_family`
/// (e.g. `mkt.triggers <[uniform(1), uniform(1)]>`).
#[pliron_attr(
    name = "mkt.triggers",
    format = "`<` `[` vec($triggers, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EventTriggerAttr {
    triggers: Vec<DimTrigger>,
}

impl EventTriggerAttr {
    pub fn new(triggers: Vec<DimTrigger>) -> Self {
        Self { triggers }
    }

    pub fn triggers(&self) -> &[DimTrigger] {
        &self.triggers
    }

    /// Total uniform trigger count if every dimension is [`DimTrigger::Uniform`].
    pub fn uniform_total(&self) -> Option<u64> {
        let mut prod = 1u64;
        for t in &self.triggers {
            let DimTrigger::Uniform(n) = *t else {
                return None;
            };
            prod = prod.checked_mul(n)?;
        }
        Some(prod)
    }
}

impl Verify for EventTriggerAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        for &t in &self.triggers {
            t.verify_trigger()?;
        }
        Ok(())
    }
}

// =======================================================================
// Structured Coordinate Index Parsing Helpers (`c<N>`)
// =======================================================================

fn parse_coord_ref<'a>(state_stream: &mut StateStream<'a>) -> ParseResult<'a, usize> {
    location()
        .and(Identifier::parser(()))
        .then(|(loc, ident): (Location, Identifier)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                let s: &str = ident.as_ref();
                if let Some(rest) = s.strip_prefix('c')
                    && let Ok(idx) = rest.parse::<usize>()
                {
                    Ok(idx).into_parse_result()
                } else {
                    Err(input_error!(
                        loc.clone(),
                        "expected coordinate ref `c<N>`, got `{s}`"
                    ))
                    .into_parse_result()
                }
            })
        })
        .parse_stream(state_stream)
        .into()
}

// =======================================================================
// TileOffsetEntry & TileOffsetAttr
// =======================================================================

/// One dimension's offset expression on `mkt.load_tile`, `mkt.store_tile`,
/// `mkt.load_async`, or `mkt.store_async`: either `c<arg_idx> * <stride>` or
/// pinned `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileOffsetEntry {
    Scaled { arg_idx: usize, stride: i64 },
    Zero,
}

impl fmt::Display for TileOffsetEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scaled { arg_idx, stride } => write!(f, "c{arg_idx} * {stride}"),
            Self::Zero => write!(f, "0"),
        }
    }
}

impl_printable_for_display!(TileOffsetEntry);

impl Parsable for TileOffsetEntry {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let scaled_p = attempt(
            combine::parser(parse_coord_ref)
                .skip(spaced(token('*')))
                .and(spaced(int_parser::<i64>()))
                .map(|(arg_idx, stride)| Self::Scaled { arg_idx, stride }),
        );
        let zero_p = location()
            .and(int_parser::<i64>())
            .then(|(loc, n): (Location, i64)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    if n == 0 {
                        Ok(Self::Zero).into_parse_result()
                    } else {
                        Err(input_error!(
                            loc.clone(),
                            "pinned tile offset must be `0`, got `{n}`"
                        ))
                        .into_parse_result()
                    }
                })
            });
        choice((scaled_p, zero_p)).parse_stream(state_stream).into()
    }
}

/// Structured per-dimension HBM tile offset map
/// (e.g. `mkt.tile_offset <[c0 * 128, c1 * 64]>`).
#[pliron_attr(
    name = "mkt.tile_offset",
    format = "`<` `[` vec($entries, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileOffsetAttr {
    entries: Vec<TileOffsetEntry>,
}

impl TileOffsetAttr {
    pub fn new(entries: Vec<TileOffsetEntry>) -> Self {
        Self { entries }
    }

    pub fn entries(&self) -> &[TileOffsetEntry] {
        &self.entries
    }
}

impl Verify for TileOffsetAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        for &e in &self.entries {
            if let TileOffsetEntry::Scaled { stride, .. } = e
                && stride <= 0
            {
                return verify_err_noloc!(MktAttrVerifyErr::NonPositiveStride { stride });
            }
        }
        Ok(())
    }
}

// =======================================================================
// EventCoordEntry & EventCoordAttr
// =======================================================================

/// One dimension's Event coordinate expression on `mkt.event_wait` or
/// `mkt.event_signal`: either `c<arg_idx> / <divisor>` or `0` (`WholeDim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventCoordEntry {
    Div { arg_idx: usize, divisor: i64 },
    Zero,
}

impl fmt::Display for EventCoordEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Div { arg_idx, divisor } => write!(f, "c{arg_idx} / {divisor}"),
            Self::Zero => write!(f, "0"),
        }
    }
}

impl_printable_for_display!(EventCoordEntry);

impl Parsable for EventCoordEntry {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let div_p = attempt(
            combine::parser(parse_coord_ref)
                .skip(spaced(token('/')))
                .and(spaced(int_parser::<i64>()))
                .map(|(arg_idx, divisor)| Self::Div { arg_idx, divisor }),
        );
        let zero_p = location()
            .and(int_parser::<i64>())
            .then(|(loc, n): (Location, i64)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    if n == 0 {
                        Ok(Self::Zero).into_parse_result()
                    } else {
                        Err(input_error!(
                            loc.clone(),
                            "whole-dim event coord must be `0`, got `{n}`"
                        ))
                        .into_parse_result()
                    }
                })
            });
        choice((div_p, zero_p)).parse_stream(state_stream).into()
    }
}

/// Structured per-dimension Event coordinate map
/// (e.g. `mkt.event_coord <[c0 / 1, c1 / 2]>`).
#[pliron_attr(
    name = "mkt.event_coord",
    format = "`<` `[` vec($entries, CharSpace(`,`)) `]` `>`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EventCoordAttr {
    entries: Vec<EventCoordEntry>,
}

impl EventCoordAttr {
    pub fn new(entries: Vec<EventCoordEntry>) -> Self {
        Self { entries }
    }

    pub fn entries(&self) -> &[EventCoordEntry] {
        &self.entries
    }
}

impl Verify for EventCoordAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        for &e in &self.entries {
            if let EventCoordEntry::Div { divisor, .. } = e
                && divisor <= 0
            {
                return verify_err_noloc!(MktAttrVerifyErr::NonPositiveDivisor { divisor });
            }
        }
        Ok(())
    }
}

// =======================================================================
// OobFill & OobFillAttr
// =======================================================================

/// Out-of-bounds element fill policy on tiled HBM loads (for padded axes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OobFill {
    Zero,
    NegInf,
    Undef,
}

impl fmt::Display for OobFill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => write!(f, "zero"),
            Self::NegInf => write!(f, "neg_inf"),
            Self::Undef => write!(f, "undef"),
        }
    }
}

impl_printable_for_display!(OobFill);

impl Parsable for OobFill {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(Identifier::parser(()))
            .then(|(loc, ident): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| match ident.as_ref() {
                    "zero" => Ok(Self::Zero).into_parse_result(),
                    "neg_inf" => Ok(Self::NegInf).into_parse_result(),
                    "undef" => Ok(Self::Undef).into_parse_result(),
                    other => Err(input_error!(
                        loc.clone(),
                        "unknown oob fill `{other}`, expected `zero`, `neg_inf`, or `undef`"
                    ))
                    .into_parse_result(),
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

/// Out-of-bounds fill policy attribute (e.g. `mkt.oob <zero>`).
#[pliron_attr(name = "mkt.oob", format = "`<` $fill `>`", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OobFillAttr {
    fill: OobFill,
}

impl OobFillAttr {
    pub const fn new(fill: OobFill) -> Self {
        Self { fill }
    }

    pub const fn fill(self) -> OobFill {
        self.fill
    }
}

// =======================================================================
// RoleKind & RoleConfigAttr
// =======================================================================

/// Warp-specialized execution role inside a warp-specialized `mkt.task_family`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleKind {
    Loader,
    Consumer,
    Storer,
}

impl fmt::Display for RoleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader => write!(f, "loader"),
            Self::Consumer => write!(f, "consumer"),
            Self::Storer => write!(f, "storer"),
        }
    }
}

impl_printable_for_display!(RoleKind);

impl Parsable for RoleKind {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(Identifier::parser(()))
            .then(|(loc, ident): (Location, Identifier)| {
                combine::parser(move |_: &mut StateStream<'a>| match ident.as_ref() {
                    "loader" => Ok(Self::Loader).into_parse_result(),
                    "consumer" => Ok(Self::Consumer).into_parse_result(),
                    "storer" => Ok(Self::Storer).into_parse_result(),
                    other => Err(input_error!(
                        loc.clone(),
                        "unknown role kind `{other}`, expected `loader`, `consumer`, or `storer`"
                    ))
                    .into_parse_result(),
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

/// Role kind + warp count + register budget attribute on `mkt.role`
/// (e.g. `mkt.role_cfg <loader, warps = 1, regs = 40>`).
#[pliron_attr(
    name = "mkt.role_cfg",
    format = "`<` $kind `, warps = ` $warps `, regs = ` $regs `>`"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RoleConfigAttr {
    kind: RoleKind,
    warps: u32,
    regs: u32,
}

impl RoleConfigAttr {
    pub const fn new(kind: RoleKind, warps: u32, regs: u32) -> Self {
        Self { kind, warps, regs }
    }

    pub const fn kind(self) -> RoleKind {
        self.kind
    }

    pub const fn warps(self) -> u32 {
        self.warps
    }

    pub const fn regs(self) -> u32 {
        self.regs
    }
}

impl Verify for RoleConfigAttr {
    fn verify(&self, _ctx: &Context) -> pliron::result::Result<()> {
        if self.warps == 0 {
            return verify_err_noloc!(MktAttrVerifyErr::ZeroWarps { kind: self.kind });
        }
        if self.regs == 0 {
            return verify_err_noloc!(MktAttrVerifyErr::ZeroRegs { kind: self.kind });
        }
        Ok(())
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use common::parse::parse_from_str;
    use pliron::{
        attribute::AttrObj, common_traits::Verify, context::Context, printable::Printable,
        result::ExpectOk,
    };

    use super::*;

    /// Round-trips every `mkt` attribute (`bounds`, `bound`, `triggers`,
    /// `tile_offset`, `event_coord`, `oob`, `role_cfg`) through print -> parse -> verify.
    #[test]
    fn mkt_attributes_roundtrip_and_verify() {
        let ctx = &mut Context::new();
        let attrs: Vec<AttrObj> = vec![
            BoundsAttr::new(vec![BoundExpr::cdiv_sym("B", 128), BoundExpr::Static(32)]).into(),
            BoundAttr::new(BoundExpr::Static(64)).into(),
            EventTriggerAttr::new(vec![
                DimTrigger::Uniform(1),
                DimTrigger::WithTail {
                    interior: 2,
                    tail: 1,
                },
            ])
            .into(),
            TileOffsetAttr::new(vec![
                TileOffsetEntry::Scaled {
                    arg_idx: 0,
                    stride: 128,
                },
                TileOffsetEntry::Zero,
            ])
            .into(),
            EventCoordAttr::new(vec![
                EventCoordEntry::Div {
                    arg_idx: 0,
                    divisor: 1,
                },
                EventCoordEntry::Div {
                    arg_idx: 1,
                    divisor: 2,
                },
                EventCoordEntry::Zero,
            ])
            .into(),
            OobFillAttr::new(OobFill::Zero).into(),
            RoleConfigAttr::new(RoleKind::Consumer, 8, 232).into(),
        ];

        for attr in attrs {
            let printed = attr.disp(ctx).to_string();
            let parsed = parse_from_str::<AttrObj>(ctx, &printed).expect_ok(ctx);
            parsed.verify(ctx).expect_ok(ctx);
            assert!(attr == parsed, "round-trip mismatch for `{printed}`");
        }
    }

    /// Catches accepting non-positive bounds/strides/divisors or zero trigger/warp/reg counts.
    #[test]
    fn mkt_attributes_reject_invalid_values() {
        let ctx = Context::new();
        assert!(
            BoundsAttr::new(vec![BoundExpr::Static(0)])
                .verify(&ctx)
                .is_err()
        );
        assert!(
            BoundsAttr::new(vec![BoundExpr::cdiv_sym("B", -1)])
                .verify(&ctx)
                .is_err()
        );
        assert!(
            EventTriggerAttr::new(vec![DimTrigger::Uniform(0)])
                .verify(&ctx)
                .is_err()
        );
        assert!(
            TileOffsetAttr::new(vec![TileOffsetEntry::Scaled {
                arg_idx: 0,
                stride: 0
            }])
            .verify(&ctx)
            .is_err()
        );
        assert!(
            EventCoordAttr::new(vec![EventCoordEntry::Div {
                arg_idx: 0,
                divisor: 0
            }])
            .verify(&ctx)
            .is_err()
        );
        assert!(
            RoleConfigAttr::new(RoleKind::Loader, 0, 40)
                .verify(&ctx)
                .is_err()
        );
        assert!(
            RoleConfigAttr::new(RoleKind::Storer, 1, 0)
                .verify(&ctx)
                .is_err()
        );
    }
}
