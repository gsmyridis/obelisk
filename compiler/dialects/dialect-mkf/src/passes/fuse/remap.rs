//! Translating axes from one kernel's iteration space into another's.

use crate::{
    access::{AccessEntry, AccessMap},
    axis::{AxisId, AxisSet},
};

/// A partial map from the axes of one kernel to the axes of another. Two axes never map to the
/// same one, because that would turn `[d0, d1]` into the diagonal `[d0, d0]`.
///
/// Entry `i` is where `d<i>` goes, or `None` if that is not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AxisRemap([Option<AxisId>; AxisId::MAX as usize]);

impl AxisRemap {
    /// The map that sends every axis to itself.
    pub(super) fn identity() -> Self {
        Self(std::array::from_fn(|i| AxisId::new(i as u8)))
    }

    /// The map implied by two kernels that access one tensor, one through `from` and the other
    /// through `to`: axes at the same dimension correspond.
    ///
    /// ```text
    /// align([d2, d0], [d0, d1]) = { d2 -> d0, d0 -> d1 }
    /// ```
    ///
    /// Returns `None` if one map has an axis where the other has a pinned zero, since that axis
    /// corresponds to nothing. The result is injective because no axis repeats within a map.
    pub(super) fn align(from: &AccessMap, to: &AccessMap) -> Option<Self> {
        if from.rank() != to.rank() {
            return None;
        }
        let mut table = [None; AxisId::MAX as usize];
        for pair in from.entries().iter().zip(to.entries()) {
            match pair {
                (AccessEntry::Axis(from), AccessEntry::Axis(to)) => {
                    table[from.index()] = Some(*to);
                }
                (AccessEntry::PinnedZero, AccessEntry::PinnedZero) => {}
                // Which position is read depends on the index operands. Their own maps say how the
                // axes behind it correspond.
                (AccessEntry::Gathered { .. }, AccessEntry::Gathered { .. }) => {}
                _ => return None,
            }
        }
        Some(Self(table))
    }

    /// Joins two partial maps. Returns `None` if they send one axis to two targets, or two axes
    /// to one target.
    pub(super) fn unify(&self, other: &Self) -> Option<Self> {
        let mut table = self.0;
        for (slot, target) in table.iter_mut().zip(other.0) {
            match (*slot, target) {
                (Some(a), Some(b)) if a != b => return None,
                (None, Some(b)) => *slot = Some(b),
                _ => {}
            }
        }
        let mut used = AxisSet::EMPTY;
        let injective = table.iter().flatten().all(|&target| used.insert(target));
        injective.then_some(Self(table))
    }

    /// Where `axis` goes, or `None` if that is not known.
    pub(super) fn map_axis(&self, axis: AxisId) -> Option<AxisId> {
        self.0[axis.index()]
    }

    /// Where every axis of `axes` goes, or `None` if that is not known for one of them.
    pub(super) fn map_set(&self, axes: AxisSet) -> Option<AxisSet> {
        axes.iter().try_fold(AxisSet::EMPTY, |out, axis| {
            Some(out.union(AxisSet::singleton(self.map_axis(axis)?)))
        })
    }

    /// `map` with every axis replaced, or `None` if the target of one is not known. The other
    /// entries stay.
    pub(super) fn map_access(&self, map: &AccessMap) -> Option<AccessMap> {
        let entries = map
            .entries()
            .iter()
            .map(|entry| match entry {
                AccessEntry::Axis(axis) => self.map_axis(*axis).map(AccessEntry::Axis),
                AccessEntry::PinnedZero | AccessEntry::Gathered { .. } => Some(*entry),
            })
            .collect::<Option<_>>()?;
        Some(AccessMap::new(entries).expect("an injective remap repeats no axis"))
    }
}
