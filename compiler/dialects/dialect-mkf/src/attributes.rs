//! MKF dialect attributes.

use common::Combiner;
use pliron::derive::pliron_attr;

use crate::{access::AccessMap, axis::AxisSet};

// =======================================================================
// AccessesAttr
// =======================================================================

/// List of per-tensor [`AccessMap`]s attached to an `mkf.kernel` header
/// (`in_accesses` or `out_accesses`, e.g. `mkf.accesses [[d0, d2], [d2, d1]]`).
///
/// Each [`AccessMap`] enforces distinct [`AxisId`](crate::axis::AxisId)s by
/// construction. Cross-checks against operand/result tensor shapes and dense
/// axis numbering live in `KernelOp::verify`.
#[pliron_attr(
    name = "mkf.accesses",
    format = "`[` vec($accesses, CharSpace(`,`)) `]`",
    verifier = "succ"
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
// CombinerAttr
// =======================================================================

/// How a reduction op combines elements, e.g. `mkf.combiner add`.
#[pliron_attr(name = "mkf.combiner", format = "$combiner", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CombinerAttr {
    combiner: Combiner,
}

impl CombinerAttr {
    pub const fn new(combiner: Combiner) -> Self {
        Self { combiner }
    }

    pub const fn combiner(self) -> Combiner {
        self.combiner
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
    use pliron::{
        attribute::AttrObj, common_traits::Verify, context::Context, printable::Printable,
        result::ExpectOk,
    };

    #[test]
    fn accesses_attr_roundtrips_and_rejects_duplicate_axis_on_parse() {
        let mut ctx = Context::new();
        let attr = AccessesAttr::new(vec![
            AccessMap::new(vec![AccessEntry::axis(0).unwrap(), AccessEntry::PinnedZero]).unwrap(),
            AccessMap::new(vec![]).unwrap(),
        ]);
        let obj: AttrObj = Box::new(attr.clone());
        let printed = obj.disp(&ctx).to_string();
        let parsed = parse_from_str::<AttrObj>(&mut ctx, &printed).expect_ok(&ctx);
        parsed.verify(&ctx).expect_ok(&ctx);
        assert_eq!(parsed.downcast_ref::<AccessesAttr>(), Some(&attr));

        assert!(parse_from_str::<AttrObj>(&mut ctx, "mkf.accesses [[d0], [d1, d1]]").is_err());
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
