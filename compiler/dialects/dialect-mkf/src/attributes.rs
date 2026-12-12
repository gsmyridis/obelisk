//! MKF dialect attributes.

use pliron::{common_traits::Verify, context::Context, derive::pliron_attr};

use crate::{access::AccessMap, axis::AxisSet};

// =======================================================================
// AccessesAttr
// =======================================================================

/// List of per-tensor [`AccessMap`]s attached to an `mkf.kernel` header
/// (`in_accesses` or `out_accesses`, e.g. `mkf.accesses [[d0, d2], [d2, d1]]`).
///
/// The verifier checks each [`AccessMap`] locally (no repeated [`AxisId`](crate::axis::AxisId)
/// within a single access map). Cross-checks against operand/result tensor
/// shapes and dense axis numbering live in `KernelOp::verify`.
#[pliron_attr(
    name = "mkf.accesses",
    format = "`[` vec($accesses, CharSpace(`,`)) `]`"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessesAttr {
    pub accesses: Vec<AccessMap>,
}

impl AccessesAttr {
    /// Creates an [`AccessesAttr`] from per-tensor [`AccessMap`]s.
    pub fn new(accesses: Vec<AccessMap>) -> Self {
        Self { accesses }
    }

    /// Returns the per-tensor [`AccessMap`]s in operand or result order.
    pub fn accesses(&self) -> &[AccessMap] {
        &self.accesses
    }
}

impl Verify for AccessesAttr {
    fn verify(&self, ctx: &Context) -> pliron::result::Result<()> {
        self.accesses.iter().try_for_each(|a| a.verify(ctx))
    }
}

// =======================================================================
// AxisSetAttr
// =======================================================================

/// Unordered set of distinct kernel [`AxisId`](crate::axis::AxisId)s attached
/// to reduction ops (e.g. `mkf.axis_set {d2}` on `mkf.contract` or `mkf.reduce`).
///
/// Stored as an [`AxisSet`], so duplicates are unrepresentable and any textual
/// permutation parses to the same canonical attribute.
#[pliron_attr(name = "mkf.axis_set", format = "$axes", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisSetAttr {
    axes: AxisSet,
}

impl AxisSetAttr {
    /// Creates an [`AxisSetAttr`] from an [`AxisSet`].
    pub const fn new(axes: AxisSet) -> Self {
        Self { axes }
    }

    /// Returns the contained [`AxisSet`].
    pub const fn axes(&self) -> AxisSet {
        self.axes
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{access::AccessEntry, axis::AxisId};
    use common::parse::parse_from_str;
    use pliron::{attribute::AttrObj, printable::Printable, result::ExpectOk};

    #[test]
    fn accesses_attr_roundtrips_and_verifies() {
        let mut ctx = Context::new();
        let attr = AccessesAttr::new(vec![
            AccessMap::new(vec![AccessEntry::axis(0).unwrap(), AccessEntry::PinnedZero]),
            AccessMap::new(vec![]),
        ]);
        let obj: AttrObj = Box::new(attr.clone());
        let printed = obj.disp(&ctx).to_string();
        let parsed = parse_from_str::<AttrObj>(&mut ctx, &printed).expect_ok(&ctx);
        parsed.verify(&ctx).expect_ok(&ctx);
        assert_eq!(parsed.downcast_ref::<AccessesAttr>(), Some(&attr));
    }

    #[test]
    fn accesses_attr_verify_rejects_duplicate_axis_within_one_access() {
        let ctx = Context::new();
        let bad = AccessesAttr::new(vec![
            AccessMap::new(vec![AccessEntry::axis(0).unwrap()]),
            AccessMap::new(vec![
                AccessEntry::axis(1).unwrap(),
                AccessEntry::axis(1).unwrap(),
            ]),
        ]);
        assert!(bad.verify(&ctx).is_err());
    }

    #[test]
    fn axis_set_attr_roundtrips_and_canonicalizes() {
        let mut ctx = Context::new();
        let d0 = AxisId::new(0).unwrap();
        let d2 = AxisId::new(2).unwrap();

        for attr in [
            AxisSetAttr::new(AxisSet::EMPTY),
            AxisSetAttr::new(AxisSet::from_axes(&[d2, d0])),
        ] {
            let obj: AttrObj = Box::new(attr);
            let printed = obj.disp(&ctx).to_string();
            let parsed = parse_from_str::<AttrObj>(&mut ctx, &printed).expect_ok(&ctx);
            parsed.verify(&ctx).expect_ok(&ctx);
            assert_eq!(parsed.downcast_ref::<AxisSetAttr>(), Some(&attr));
        }

        assert!(parse_from_str::<AttrObj>(&mut ctx, "mkf.axis_set {d0, d0}").is_err());
    }
}
