use std::fmt;

use pliron::{
    combine::{self, Parser, choice},
    common_traits::Verify,
    context::Context,
    derive::format,
    impl_printable_for_display, input_error,
    irfmt::parsers::{location, number_as_string_parser},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    verify_err_noloc,
};

use crate::axis::{AxisId, AxisSet};

// =======================================================================
// AccessEntry
// =======================================================================

/// A single dimension entry in a tensor access map: either a kernel [`AxisId`]
/// (`d0`, `d1`, ...) or `0` pinning a size-1 tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessEntry {
    Axis(AxisId),
    PinnedZero,
}

impl AccessEntry {
    /// Creates an [`AccessEntry::Axis`] from a raw axis index, returning `None`
    /// if `id >= AxisId::MAX`.
    pub fn axis(id: u8) -> Option<Self> {
        let id = AxisId::new(id)?;
        Some(Self::Axis(id))
    }
}

impl fmt::Display for AccessEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Axis(id) => write!(f, "{id}"),
            Self::PinnedZero => write!(f, "0"),
        }
    }
}

impl_printable_for_display!(AccessEntry);

impl Parsable for AccessEntry {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let pinned_zero =
            location()
                .and(number_as_string_parser())
                .then(|(loc, raw): (Location, String)| {
                    combine::parser(move |_: &mut StateStream<'a>| {
                        if raw == "0" {
                            Ok(Self::PinnedZero).into_parse_result()
                        } else {
                            Err(input_error!(
                                loc.clone(),
                                "pinned access dimension must be `0`, got `{raw}`"
                            ))
                            .into_parse_result()
                        }
                    })
                });

        choice((AxisId::parser(()).map(Self::Axis), pinned_zero))
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// AccessMap
// =======================================================================

/// Projected-permutation access map for a single tensor operand or result of an
/// `mkf.kernel` (e.g. `[d0, d2]`, `[0, d1]`, or `[]`).
///
/// Order matters: entry `i` indexes tensor dimension `i`, so `[d0, d1]` and
/// `[d1, d0]` are distinct (swapping entries represents a transpose).
///
/// Each entry binds its tensor dimension to either a distinct kernel [`AxisId`]
/// or [`AccessEntry::PinnedZero`] for a size-1 dimension, keeping every tiled
/// task's footprint an exact axis-aligned box.
#[format("`[` vec($entries, CharSpace(`,`)) `]`")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessMap {
    entries: Vec<AccessEntry>,
}

impl AccessMap {
    /// Creates an [`AccessMap`] from its per-dimension entries.
    pub fn new(entries: Vec<AccessEntry>) -> Self {
        Self { entries }
    }

    /// Returns the per-dimension entries in tensor-dimension order.
    pub fn entries(&self) -> &[AccessEntry] {
        &self.entries
    }

    /// Returns the rank of the accessed tensor.
    pub fn rank(&self) -> usize {
        self.entries.len()
    }

    /// Returns the unordered set of non-pinned [`AxisId`]s referenced by this
    /// access map.
    ///
    /// These are the axes of the corresponding `mkf.field` inside the kernel
    /// body (e.g. `[0, d2, d0]` becomes `{d0, d2}`).
    pub fn axis_set(&self) -> AxisSet {
        let mut set = AxisSet::EMPTY;
        for entry in &self.entries {
            if let AccessEntry::Axis(id) = *entry {
                set.insert(id);
            }
        }
        set
    }
}

impl Verify for AccessMap {
    fn verify(&self, _: &Context) -> pliron::result::Result<()> {
        let mut seen = AxisSet::new();
        for entry in &self.entries {
            if let &AccessEntry::Axis(id) = entry
                && !seen.insert(id)
            {
                return verify_err_noloc!("duplicate axis {id} in access map");
            }
        }
        Ok(())
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use common::parse::parse_from_str;
    use pliron::context::Context;

    #[test]
    fn access_entry_rejects_non_zero_pinned_literals() {
        let mut ctx = Context::new();
        for input in ["1", "-1", "-0", "01"] {
            assert!(
                parse_from_str::<AccessEntry>(&mut ctx, input).is_err(),
                "should reject pinned literal: {input}"
            );
        }
    }

    #[test]
    fn access_map_axis_set_drops_pinned_zeros() {
        let d0 = AxisId::new(0).unwrap();
        let d2 = AxisId::new(2).unwrap();
        let map = AccessMap::new(vec![
            AccessEntry::PinnedZero,
            AccessEntry::Axis(d2),
            AccessEntry::PinnedZero,
            AccessEntry::Axis(d0),
        ]);
        assert_eq!(map.axis_set(), AxisSet::from_axes(&[d0, d2]));
    }

    #[test]
    fn access_map_verify_rejects_duplicate_axis_and_allows_multiple_pinned_zeros() {
        let ctx = Context::new();
        let valid = AccessMap::new(vec![
            AccessEntry::PinnedZero,
            AccessEntry::axis(0).unwrap(),
            AccessEntry::PinnedZero,
        ]);
        assert!(valid.verify(&ctx).is_ok());

        let dup = AccessMap::new(vec![
            AccessEntry::axis(0).unwrap(),
            AccessEntry::axis(1).unwrap(),
            AccessEntry::axis(0).unwrap(),
        ]);
        assert!(dup.verify(&ctx).is_err());
    }
}
