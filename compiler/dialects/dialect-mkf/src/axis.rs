use std::fmt;

use pliron::{
    combine::{self, Parser, many1, parser::char::digit, token},
    impl_printable_for_display, input_error,
    irfmt::parsers::{delimited_list_parser, location},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
};

// =======================================================================
// AxisId
// =======================================================================

/// Positional identifier for an iteration axis of an `mkf.kernel`
/// (`d0`, `d1`, ...).
///
/// Axes are identified by position rather than local names so structurally identical
/// fields and attributes intern identically in Pliron, extent lookups are `O(1)`
/// slice accesses, and fusion can remap axes without variable capture.
///
/// Guaranteed to be strictly less than [`AxisId::MAX`], so bitmask shifts in an
/// axis bitset can never overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AxisId(u8);

impl AxisId {
    /// Maximum number of axes in an `AxisSet`.
    pub const MAX: u8 = 32;

    /// Creates a new `AxisId` from a raw index.
    ///
    /// Returns `None` if `index >= AxisId::MAX`.
    pub const fn new(index: u8) -> Option<Self> {
        match index {
            0..Self::MAX => Some(Self(index)),
            _ => None,
        }
    }

    /// Creates a new `AxisId` from a raw index.
    ///
    /// # Panics
    ///
    /// When `index >= AxisId::MAX`.
    pub fn id(index: u8) -> AxisId {
        AxisId::new(index).unwrap()
    }

    /// Returns the axis-ID as usize index.
    pub const fn index(&self) -> usize {
        self.0 as usize
    }

    /// Returns the raw inner axis-ID value.
    pub const fn inner(&self) -> u8 {
        self.0
    }
}

impl fmt::Display for AxisId {
    fn fmt(&self, w: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(w, "d{}", self.0)
    }
}

impl_printable_for_display!(AxisId);

impl Parsable for AxisId {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        location()
            .and(token('d').with(many1::<String, _, _>(digit())))
            .then(|(loc, digits): (Location, String)| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    digits
                        .parse::<u8>()
                        .ok()
                        .and_then(AxisId::new)
                        .ok_or_else(|| {
                            input_error!(
                                loc.clone(),
                                "axis index `d{digits}` out of range (expected d0..d{})",
                                Self::MAX - 1
                            )
                        })
                        .into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// AxisSet
// =======================================================================

/// Compact, allocation-free unordered set of positional [`AxisId`]s.
///
/// Prints canonically in ascending axis order with braces (e.g. `{d0, d2}`) and
/// accepts any permutation on parse while rejecting duplicate axes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisSet(u32);

impl AxisSet {
    /// An empty `AxisSet`.
    pub const EMPTY: Self = Self(0);

    /// Creates an empty `AxisSet`.
    pub const fn new() -> Self {
        Self(0)
    }

    /// Creates an `AxisSet` containing a single [`AxisId`].
    pub const fn singleton(axis: AxisId) -> Self {
        Self(1 << axis.inner())
    }

    /// Creates a new `AxisSet` from an `IntoIterator` of `AxisId`.
    ///
    /// It does not check that the resulting `Iterator` does not yield
    /// the same `AxisId` more than once, the effect is the same.
    pub fn from_axes<'a>(axes: impl IntoIterator<Item = &'a AxisId>) -> Self {
        let bitset = axes.into_iter().fold(0, |acc, id| acc | (1 << id.inner()));
        Self(bitset)
    }

    /// Inserts an `AxisId` to the `AxisSet`, and returns whether the
    /// axis is newly added.
    ///
    /// If the axis is not contained in the set, it returns `true`;
    /// `false` otherwise.
    pub fn insert(&mut self, axis: AxisId) -> bool {
        let new = self.0 & (1 << axis.inner()) == 0;
        self.0 |= 1 << axis.inner();
        new
    }

    /// Returns `true` if the provided axis is contained in the set.
    pub fn contains(&self, axis: AxisId) -> bool {
        self.0 & (1 << axis.inner()) != 0
    }

    /// Returns the number of axes in the set.
    pub fn len(&self) -> usize {
        u32::count_ones(self.0) as usize
    }

    /// Returns true if the set is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the highest [`AxisId`] in the set, or `None` if empty.
    pub const fn max_axis(self) -> Option<AxisId> {
        if self.0 == 0 {
            None
        } else {
            AxisId::new((31 - self.0.leading_zeros()) as u8)
        }
    }

    /// Iterates over the axes in ascending [`AxisId`] order.
    pub const fn iter(self) -> AxisSetIter {
        AxisSetIter {
            inner: self,
            cursor: 0,
        }
    }

    /// Returns the union of `self` and `other`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of `self` and `other`.
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns the axes in `self` that are not in `other`.
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns `true` if every axis in `self` is also in `other`.
    pub const fn is_subset(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }
}

impl fmt::Display for AxisSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        for (i, axis) in self.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{axis}")?;
        }
        write!(f, "}}")
    }
}

impl_printable_for_display!(AxisSet);

impl Parsable for AxisSet {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let entry = location().and(AxisId::parser(()));
        delimited_list_parser('{', '}', ',', entry)
            .then(|entries: Vec<(Location, AxisId)>| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    let mut set = AxisSet::EMPTY;
                    for (loc, axis) in &entries {
                        if !set.insert(*axis) {
                            return Err(input_error!(
                                loc.clone(),
                                "duplicate axis `{axis}` in axis set"
                            ))
                            .into_parse_result();
                        }
                    }
                    Ok(set).into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

impl IntoIterator for AxisSet {
    type Item = AxisId;
    type IntoIter = AxisSetIter;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for &AxisSet {
    type Item = AxisId;
    type IntoIter = AxisSetIter;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// =======================================================================
// AxisSetIter
// =======================================================================

pub struct AxisSetIter {
    inner: AxisSet,
    cursor: u8,
}

impl Iterator for AxisSetIter {
    type Item = AxisId;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let id = AxisId::new(self.cursor)?;
            self.cursor += 1;
            if self.inner.contains(id) {
                return Some(id);
            }
        }
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::parse::parse_from_str;
    use pliron::{context::Context, printable::Printable, result::ExpectOk};

    #[test]
    fn axis_id_roundtrips_at_bounds() {
        let mut ctx = Context::new();
        for raw in [0, AxisId::MAX - 1] {
            let axis = AxisId::new(raw).expect("valid axis index");
            let printed = axis.disp(&ctx).to_string();
            let parsed = parse_from_str::<AxisId>(&mut ctx, &printed).expect_ok(&ctx);
            assert_eq!(parsed, axis);
        }
    }

    #[test]
    fn axis_id_rejects_invalid_text() {
        let mut ctx = Context::new();
        for input in [
            "d32",  // hits AxisId::MAX boundary
            "d256", // overflows u8 before AxisId::new
            "d 0",  // whitespace inside token
            "d+0",  // sign accepted by int_parser
            "d",    // missing digits
        ] {
            assert!(
                parse_from_str::<AxisId>(&mut ctx, input).is_err(),
                "should reject: {input}"
            );
        }
    }

    #[test]
    fn axis_set_from_axes_sets_boundary_bits_and_deduplicates() {
        let d0 = AxisId::new(0).unwrap();
        let d1 = AxisId::new(1).unwrap();
        let d31 = AxisId::new(AxisId::MAX - 1).unwrap();

        let set = AxisSet::from_axes(&[d0, d31, d0]);
        assert!(set.contains(d0));
        assert!(set.contains(d31));
        assert!(!set.contains(d1));
        assert_eq!(set.len(), 2);
        assert_eq!(set.max_axis(), Some(d31));
    }

    #[test]
    fn axis_set_parse_canonicalizes_order_and_rejects_duplicates() {
        let mut ctx = Context::new();
        let a = parse_from_str::<AxisSet>(&mut ctx, "{d2, d0}").expect_ok(&ctx);
        let b = parse_from_str::<AxisSet>(&mut ctx, "{d0, d2}").expect_ok(&ctx);
        assert_eq!(a, b);
        assert_eq!(a.disp(&ctx).to_string(), "{d0, d2}");

        assert!(parse_from_str::<AxisSet>(&mut ctx, "{d0, d0}").is_err());
    }

    #[test]
    fn axis_set_iter_empty_yields_nothing() {
        assert_eq!(AxisSet::EMPTY.iter().next(), None);
        assert_eq!(AxisSet::EMPTY.max_axis(), None);
    }

    #[test]
    fn axis_set_iter_gaps_and_bounds() {
        let d2 = AxisId::new(2).unwrap();
        let d31 = AxisId::new(AxisId::MAX - 1).unwrap();

        let set = AxisSet::from_axes(&[d31, d2]);
        let yielded: Vec<_> = set.iter().collect();
        assert_eq!(yielded, vec![d2, d31]);
    }
}
