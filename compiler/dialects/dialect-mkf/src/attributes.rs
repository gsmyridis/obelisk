//! Attributes of `mkf` ops. Each wraps one value type of this crate or of `common`.

use common::Combiner;
use pliron::derive::pliron_attr;

use crate::{access::AccessMap, axis::AxisSet};

// =======================================================================
// AccessesAttr
// =======================================================================

/// The access maps of a kernel's operands (`in_accesses`) or results (`out_accesses`), in order,
/// e.g. `mkf.accesses [[d0, d2], [d2, d1]]`.
///
/// Whether they fit the tensors they index is checked by the kernel's verifier.
#[pliron_attr(
    name = "mkf.accesses",
    format = "`[` vec($accesses, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessesAttr {
    accesses: Vec<AccessMap>,
}

impl AccessesAttr {
    /// Wraps one map per tensor.
    pub fn new(accesses: Vec<AccessMap>) -> Self {
        Self { accesses }
    }

    /// The maps, one per operand or result.
    pub fn accesses(&self) -> &[AccessMap] {
        &self.accesses
    }
}

// =======================================================================
// AxisSetAttr
// =======================================================================

/// The axes that a reduction op reduces, e.g. `mkf.axis_set {d2}`.
#[pliron_attr(name = "mkf.axis_set", format = "$axes", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisSetAttr {
    axes: AxisSet,
}

impl AxisSetAttr {
    /// Wraps `axes`.
    pub const fn new(axes: AxisSet) -> Self {
        Self { axes }
    }

    /// The axes.
    pub const fn axes(&self) -> AxisSet {
        self.axes
    }
}

// =======================================================================
// CombinerAttr
// =======================================================================

/// How a reduction op combines elements, e.g. `mkf.combiner add`.
///
/// `mkg` and `mkt` have the same attribute under their own prefix, which is part of the IR text.
/// The three share [`Combiner`].
#[pliron_attr(name = "mkf.combiner", format = "$combiner", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CombinerAttr {
    combiner: Combiner,
}

impl CombinerAttr {
    /// Wraps `combiner`.
    pub const fn new(combiner: Combiner) -> Self {
        Self { combiner }
    }

    /// The combiner.
    pub const fn combiner(self) -> Combiner {
        self.combiner
    }
}
