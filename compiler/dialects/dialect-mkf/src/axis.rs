//! Axes of a kernel's iteration space, named by position, and sets of them.
//!
//! ```text
//! C[d0, d1] = sum over d2 of A[d0, d2] * B[d2, d1]
//! ```
//!
//! Here the iteration space is `{d0, d1, d2}`, `d0` and `d1` are free axes, and `d2` is a
//! reduction axis. An axis has no name of its own: two kernels that compute the same thing are
//! then equal as text and as types, and fusion renumbers axes without having to rename anything.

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

/// One axis of a kernel's iteration space, by position: `d0`, `d1`, ...
///
/// The index is always below [`AxisId::MAX`], which [`AxisSet`] relies on when it shifts by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AxisId(u8);

impl AxisId {
    /// Number of axes a kernel may have: one per bit of [`AxisSet`].
    pub const MAX: u8 = 32;

    /// The axis at position `index`, or `None` if `index >= AxisId::MAX`.
    pub const fn new(index: u8) -> Option<Self> {
        match index {
            0..Self::MAX => Some(Self(index)),
            _ => None,
        }
    }

    /// The axis at position `index`, for an index already known to be valid.
    ///
    /// # Panics
    ///
    /// Panics if `index >= AxisId::MAX`.
    pub fn id(index: u8) -> Self {
        Self::new(index).expect("axis index below AxisId::MAX")
    }

    /// The position, for indexing a table with one entry per axis.
    pub const fn index(&self) -> usize {
        self.0 as usize
    }

    /// The position as stored.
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

/// An unordered set of axes, stored as a bitmask.
///
/// It prints in ascending order, e.g. `{d0, d2}`. The parser accepts any order and rejects
/// a repeated axis.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisSet(u32);

impl AxisSet {
    /// The set with no axes: those of a scalar.
    pub const EMPTY: Self = Self(0);

    /// The set that holds only `axis`.
    pub const fn singleton(axis: AxisId) -> Self {
        Self(1 << axis.inner())
    }

    /// The set of all `axes`. Repeated axes count once.
    pub fn from_axes<'a>(axes: impl IntoIterator<Item = &'a AxisId>) -> Self {
        axes.into_iter()
            .fold(Self::EMPTY, |set, &axis| set.union(Self::singleton(axis)))
    }

    /// Adds `axis`. Returns `false` if the set already held it.
    pub fn insert(&mut self, axis: AxisId) -> bool {
        let new = !self.contains(axis);
        self.0 |= 1 << axis.inner();
        new
    }

    /// Whether `axis` is in the set.
    pub fn contains(&self, axis: AxisId) -> bool {
        self.0 & (1 << axis.inner()) != 0
    }

    /// The number of axes in the set.
    pub fn len(&self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether the set has no axes.
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    /// Iterates over the axes in ascending order.
    pub const fn iter(self) -> AxisSetIter {
        AxisSetIter { rest: self }
    }

    /// The axes in `self` or `other`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The axes in both `self` and `other`.
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The axes in `self` that are not in `other`.
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Whether every axis in `self` is also in `other`.
    pub const fn is_subset(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }
}

impl fmt::Display for AxisSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let axes: Vec<String> = self.iter().map(|axis| axis.to_string()).collect();
        write!(f, "{{{}}}", axes.join(", "))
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

/// Iterator over an [`AxisSet`] in ascending order.
pub struct AxisSetIter {
    rest: AxisSet,
}

impl Iterator for AxisSetIter {
    type Item = AxisId;

    fn next(&mut self) -> Option<AxisId> {
        // An empty set has 32 trailing zeros, which is not a valid axis.
        let lowest = AxisId::new(self.rest.0.trailing_zeros() as u8)?;
        self.rest = self.rest.difference(AxisSet::singleton(lowest));
        Some(lowest)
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

    /// Catches an off-by-one at the last axis, which is also the top bit of the set.
    #[test]
    fn last_axis_parses_and_the_next_does_not() {
        let ctx = &mut Context::new();
        let last = parse_from_str::<AxisId>(ctx, "d31").expect_ok(ctx);
        assert_eq!(last, AxisId::id(AxisId::MAX - 1));
        for input in [
            "d32",  // the first index past AxisId::MAX
            "d256", // overflows u8 before AxisId::new sees it
            "d+0",  // a sign, which Rust's integer parser would accept
        ] {
            assert!(
                parse_from_str::<AxisId>(ctx, input).is_err(),
                "should reject: {input}"
            );
        }
    }

    /// Two spellings of one set must be the same type, or equal fields would not compare equal.
    #[test]
    fn set_ignores_the_order_of_its_text_and_rejects_duplicates() {
        let ctx = &mut Context::new();
        let set = parse_from_str::<AxisSet>(ctx, "{d2, d0}").expect_ok(ctx);
        assert_eq!(set.disp(ctx).to_string(), "{d0, d2}");
        assert!(parse_from_str::<AxisSet>(ctx, "{d0, d0}").is_err());
    }

    /// Catches an iterator that skips the top bit, stops at a gap or does not end.
    #[test]
    fn iter_yields_each_axis_once_in_ascending_order() {
        let (d2, d31) = (AxisId::id(2), AxisId::id(31));
        let yielded: Vec<_> = AxisSet::from_axes(&[d31, d2, d31]).iter().collect();
        assert_eq!(yielded, [d2, d31]);
        assert_eq!(AxisSet::EMPTY.iter().next(), None);
    }
}
