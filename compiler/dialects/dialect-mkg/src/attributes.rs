//! MKG dialect attributes.

use common::{AttnConfig, Combiner};
use pliron::derive::pliron_attr;

// =======================================================================
// DimsAttr
// =======================================================================

/// An ordered list of tensor dimension numbers, e.g. `mkg.dims [0, 2]`.
///
/// The op that carries it decides what they mean: the dimensions that
/// `mkg.reduce` removes, or the result dimensions that the operand of
/// `mkg.broadcast` maps to.
#[pliron_attr(
    name = "mkg.dims",
    format = "`[` vec($dims, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DimsAttr {
    pub dims: Vec<usize>,
}

impl DimsAttr {
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// The first entry that is out of range for `rank` or repeats an earlier one.
    pub fn first_invalid(&self, rank: usize) -> Option<usize> {
        self.dims
            .iter()
            .enumerate()
            .find(|&(i, d)| *d >= rank || self.dims[..i].contains(d))
            .map(|(_, &d)| d)
    }
}

// =======================================================================
// CombinerAttr
// =======================================================================

/// How a reduction op combines elements, e.g. `mkg.combiner add`.
#[pliron_attr(name = "mkg.combiner", format = "$combiner", verifier = "succ")]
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
// AttnConfigAttr
// =======================================================================

/// Static grouped-query attention hyperparameters, e.g.
/// `mkg.attn_config <heads = 16, kv_heads = 8, head_dim = 128, scale = 0.08838834764831845, eps = 1e-6>`.
#[pliron_attr(name = "mkg.attn_config", format = "$config", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttnConfigAttr {
    config: AttnConfig,
}

impl AttnConfigAttr {
    pub const fn new(config: AttnConfig) -> Self {
        Self { config }
    }

    pub const fn config(self) -> AttnConfig {
        self.config
    }
}
