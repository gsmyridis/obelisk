//! Access maps: which axis of the kernel indexes each dimension of a tensor.
//!
//! In `C[d0, d1] = sum over d2 of A[d0, d2] * B[d2, d1]` the access map of `B` is `[d2, d1]`.
//! Every map is a projected permutation: it may leave axes out and reorder them, but it uses
//! each axis at most once and never adds axes together. A tile of the iteration space therefore
//! always touches an exact box of each tensor, one interval per dimension, which is what lets
//! later levels count the Tasks a consumer waits for without approximating.

use std::fmt;

use pliron::{
    combine::{self, Parser, choice},
    impl_printable_for_display, input_err_noloc, input_error,
    irfmt::parsers::{delimited_list_parser, location, number_as_string_parser},
    location::Location,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
};

use crate::axis::{AxisId, AxisSet};

// =======================================================================
// AccessEntry
// =======================================================================

/// What indexes one tensor dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessEntry {
    /// An axis, written `d0`, `d1`, ...
    Axis(AxisId),
    /// Always position 0 of a size-1 dimension, written `0`. It keeps the dimension out of the
    /// iteration space, which would otherwise have an axis that never moves.
    PinnedZero,
}

impl AccessEntry {
    /// The entry for the axis at position `index`, or `None` if `index >= AxisId::MAX`.
    pub fn axis(index: u8) -> Option<Self> {
        AxisId::new(index).map(Self::Axis)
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

/// The access map of one operand or result of a kernel, e.g. `[d0, d2]`, `[0, d1]` or `[]`.
///
/// Entry `i` indexes tensor dimension `i`, so `[d0, d1]` and `[d1, d0]` differ by a transpose.
/// No axis appears twice, because both ways to make a map ([`AccessMap::new`] and the parser)
/// reject that. `0` may appear any number of times.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessMap {
    entries: Vec<AccessEntry>,
}

impl AccessMap {
    /// Creates a map from one entry per tensor dimension.
    ///
    /// # Errors
    ///
    /// Returns an error if an axis appears more than once.
    pub fn new(entries: Vec<AccessEntry>) -> pliron::result::Result<Self> {
        if let Some((_, id)) = find_repeated_axis(&entries) {
            return input_err_noloc!("duplicate axis `{id}` in access map");
        }
        Ok(Self { entries })
    }

    /// The entries, in the order of the tensor's dimensions.
    pub fn entries(&self) -> &[AccessEntry] {
        &self.entries
    }

    /// The rank of the tensor that this map indexes.
    pub fn rank(&self) -> usize {
        self.entries.len()
    }

    /// The axes in the order of the tensor's dimensions, without pinned zeros: `[0, d2, d0]`
    /// gives `d2, d0`.
    pub fn axis_ids(&self) -> Vec<AxisId> {
        self.entries
            .iter()
            .filter_map(|entry| match entry {
                AccessEntry::Axis(axis) => Some(*axis),
                AccessEntry::PinnedZero => None,
            })
            .collect()
    }

    /// The axes as a set, which is what the tensor's `mkf.field` inside the kernel varies over:
    /// `[0, d2, d0]` gives `{d0, d2}`.
    pub fn axis_set(&self) -> AxisSet {
        AxisSet::from_axes(&self.axis_ids())
    }
}

/// The first axis that repeats an earlier one, and the dimension where it does.
fn find_repeated_axis(entries: &[AccessEntry]) -> Option<(usize, AxisId)> {
    let mut seen = AxisSet::EMPTY;
    entries
        .iter()
        .enumerate()
        .find_map(|(i, entry)| match entry {
            AccessEntry::Axis(axis) if !seen.insert(*axis) => Some((i, *axis)),
            _ => None,
        })
}

impl fmt::Display for AccessMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries: Vec<String> = self.entries.iter().map(ToString::to_string).collect();
        write!(f, "[{}]", entries.join(", "))
    }
}

impl_printable_for_display!(AccessMap);

impl Parsable for AccessMap {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(state_stream: &mut StateStream<'a>, _arg: ()) -> ParseResult<'a, Self> {
        let entry = location().and(AccessEntry::parser(()));
        delimited_list_parser('[', ']', ',', entry)
            .then(|located: Vec<(Location, AccessEntry)>| {
                combine::parser(move |_: &mut StateStream<'a>| {
                    let entries: Vec<_> = located.iter().map(|(_, entry)| *entry).collect();
                    if let Some((i, id)) = find_repeated_axis(&entries) {
                        let loc = located[i].0.clone();
                        return Err(input_error!(loc, "duplicate axis `{id}` in access map"))
                            .into_parse_result();
                    }
                    Ok(Self { entries }).into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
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

    /// `[0, d1]` pins a dimension to position 0. Nothing downstream can pin it elsewhere, so
    /// `[1, d1]` must not parse.
    #[test]
    fn only_a_literal_zero_pins_a_dimension() {
        let ctx = &mut Context::new();
        for input in ["1", "-1", "-0", "01"] {
            assert!(
                parse_from_str::<AccessEntry>(ctx, input).is_err(),
                "should reject: {input}"
            );
        }
    }

    /// The duplicate check must look at axes only: two size-1 dimensions are legal. It must also
    /// run on both ways to make a map.
    #[test]
    fn repeated_axis_is_rejected_but_repeated_zero_is_not() {
        let ctx = &mut Context::new();
        let (d0, zero) = (AccessEntry::Axis(AxisId::id(0)), AccessEntry::PinnedZero);

        let map = AccessMap::new(vec![zero, d0, zero]).expect_ok(ctx);
        assert_eq!(map.axis_set(), AxisSet::singleton(AxisId::id(0)));
        let printed = map.disp(ctx).to_string();
        let parsed = parse_from_str::<AccessMap>(ctx, &printed).expect_ok(ctx);
        assert_eq!(parsed, map);

        assert!(AccessMap::new(vec![d0, zero, d0]).is_err());
        assert!(parse_from_str::<AccessMap>(ctx, "[d0, 0, d0]").is_err());
    }
}
