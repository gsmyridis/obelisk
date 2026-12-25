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
/// task's footprint an exact axis-aligned box. Uniqueness of non-pinned
/// [`AxisId`]s is enforced by construction in both [`AccessMap::new`] and
/// [`Parsable::parse`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessMap {
    entries: Vec<AccessEntry>,
}

impl AccessMap {
    /// Creates an [`AccessMap`] from its per-dimension entries.
    ///
    /// # Errors
    ///
    /// Returns an error if the same [`AxisId`] appears more than once in
    /// `entries` (multiple [`AccessEntry::PinnedZero`]s are allowed).
    pub fn new(entries: Vec<AccessEntry>) -> pliron::result::Result<Self> {
        if let Some(id) = find_duplicate_entry(&entries) {
            return input_err_noloc!("duplicate axis `{id}` in access map");
        }
        Ok(Self { entries })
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

    /// Returns the non-pinned [`AxisId`]s in tensor-dimension order (unlike
    /// [`axis_set`](Self::axis_set), which is unordered; e.g. `[0, d2, d0]`
    /// becomes `[d2, d0]`).
    pub fn axis_ids(&self) -> Vec<AxisId> {
        self.entries
            .iter()
            .filter_map(|e| match e {
                AccessEntry::Axis(ax) => Some(*ax),
                AccessEntry::PinnedZero => None,
            })
            .collect()
    }
}

fn find_duplicate_entry(entries: &[AccessEntry]) -> Option<AxisId> {
    let mut seen = AxisSet::new();
    for entry in entries {
        if let &AccessEntry::Axis(id) = entry
            && !seen.insert(id)
        {
            return Some(id);
        }
    }
    None
}

impl fmt::Display for AccessMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, entry) in self.entries.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{entry}")?;
        }
        write!(f, "]")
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
                    let mut seen = AxisSet::EMPTY;
                    let mut entries = Vec::with_capacity(located.len());
                    for (loc, entry) in &located {
                        if let AccessEntry::Axis(id) = *entry
                            && !seen.insert(id)
                        {
                            return Err(input_error!(
                                loc.clone(),
                                "duplicate axis `{id}` in access map"
                            ))
                            .into_parse_result();
                        }
                        entries.push(*entry);
                    }
                    Ok(Self { entries }).into_parse_result()
                })
            })
            .parse_stream(state_stream)
            .into()
    }
}

// =======================================================================
// AxisRemap
// =======================================================================

/// Stack-allocated positional axis remap (`[Option<AxisId>; AxisId::MAX]`)
/// translating axes from one kernel's iteration space into another's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisRemap([Option<AxisId>; AxisId::MAX as usize]);

impl AxisRemap {
    /// Identity remap sending every `AxisId` to itself.
    pub fn identity() -> Self {
        let mut table = [None; AxisId::MAX as usize];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = AxisId::new(i as u8);
        }
        Self(table)
    }

    /// Computes a bijective axis remap from `c_in` (consumer) to `p_out`
    /// (producer) along their shared boundary tensor.
    ///
    /// Returns `None` if ranks differ or if a `PinnedZero` aligns against a
    /// real `AxisId` on a size-1 dimension. Duplicate axes within either
    /// `AccessMap` are impossible by construction.
    pub fn align(p_out: &AccessMap, c_in: &AccessMap) -> Option<Self> {
        if p_out.rank() != c_in.rank() {
            return None;
        }
        let mut table = [None; AxisId::MAX as usize];
        let mut used_targets = AxisSet::EMPTY;

        for (&p_entry, &c_entry) in p_out.entries().iter().zip(c_in.entries()) {
            match (p_entry, c_entry) {
                (AccessEntry::PinnedZero, AccessEntry::PinnedZero) => {}
                (AccessEntry::Axis(p_ax), AccessEntry::Axis(c_ax)) => {
                    debug_assert!(
                        table[c_ax.index()].is_none(),
                        "AccessMap invariant violated: duplicate axis {c_ax}"
                    );
                    debug_assert!(
                        used_targets.insert(p_ax),
                        "AccessMap invariant violated: duplicate axis {p_ax}"
                    );
                    table[c_ax.index()] = Some(p_ax);
                }
                _ => return None,
            }
        }
        Some(Self(table))
    }

    /// Joins two partial remaps. Returns `None` if they send one axis to two
    /// targets or two axes to one target.
    pub fn unify(&self, other: &Self) -> Option<Self> {
        let mut table = self.0;
        for (slot, target) in table.iter_mut().zip(other.0) {
            match (*slot, target) {
                (Some(a), Some(b)) if a != b => return None,
                (None, Some(b)) => *slot = Some(b),
                _ => {}
            }
        }
        let mut used = AxisSet::new();
        let injective = table.iter().flatten().all(|&target| used.insert(target));
        injective.then_some(Self(table))
    }

    /// Translates a single [`AxisId`], returning `None` if unmapped.
    pub fn map_axis(&self, axis: AxisId) -> Option<AxisId> {
        self.0[axis.index()]
    }

    /// Translates every axis in `axes`, returning `None` if any axis is unmapped.
    pub fn apply_set(&self, axes: AxisSet) -> Option<AxisSet> {
        let mut out = AxisSet::EMPTY;
        for axis in axes {
            out.insert(self.map_axis(axis)?);
        }
        Some(out)
    }

    /// Translates every axis entry in `map`, preserving `PinnedZero`s and
    /// returning `None` if any axis is unmapped.
    pub fn apply_to(&self, map: &AccessMap) -> Option<AccessMap> {
        let mut entries = Vec::with_capacity(map.rank());
        for &entry in map.entries() {
            match entry {
                AccessEntry::PinnedZero => entries.push(AccessEntry::PinnedZero),
                AccessEntry::Axis(ax) => entries.push(AccessEntry::Axis(self.map_axis(ax)?)),
            }
        }
        Some(AccessMap::new(entries).expect("bijective axis remap preserves axis uniqueness"))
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
        ])
        .unwrap();
        assert_eq!(map.axis_set(), AxisSet::from_axes(&[d0, d2]));
    }

    #[test]
    fn access_map_rejects_duplicate_axis_and_allows_multiple_pinned_zeros() {
        let mut ctx = Context::new();
        let valid = AccessMap::new(vec![
            AccessEntry::PinnedZero,
            AccessEntry::axis(0).unwrap(),
            AccessEntry::PinnedZero,
        ])
        .unwrap();
        let printed = valid.disp(&ctx).to_string();
        assert_eq!(
            parse_from_str::<AccessMap>(&mut ctx, &printed).expect_ok(&ctx),
            valid
        );

        assert!(
            AccessMap::new(vec![
                AccessEntry::axis(0).unwrap(),
                AccessEntry::axis(1).unwrap(),
                AccessEntry::axis(0).unwrap(),
            ])
            .is_err()
        );
        assert!(parse_from_str::<AccessMap>(&mut ctx, "[d0, d1, d0]").is_err());
    }
}
