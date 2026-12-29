//! The attributes of `mkg` ops.
//!
//! [`CombinerAttr`] and [`AttentionConfigAttr`] only put a value from `common` into the IR. Other
//! dialects have attributes of their own for the same values, because the printed name of an
//! attribute starts with its dialect.

use common::{AttentionConfig, Combiner};
use pliron::derive::pliron_attr;

// =======================================================================
// DimsAttr
// =======================================================================

/// An ordered list of tensor dimension numbers, e.g. `mkg.dims [0, 2]`.
///
/// The op that carries it decides what they mean: the dimensions that
/// `mkg.reduce` removes, the result dimensions that the operand of
/// `mkg.broadcast` maps to, or the permutation of `mkg.transpose`.
#[pliron_attr(
    name = "mkg.dims",
    format = "`[` vec($dims, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DimsAttr {
    dims: Vec<usize>,
}

impl DimsAttr {
    /// The list `dims`, in this order.
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// The dimension numbers, in order.
    pub fn dims(&self) -> &[usize] {
        &self.dims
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
// SliceAttr
// =======================================================================

/// The elements `start..start + size` of dimension `dim`: `<dim = 1, start = 0, size = 2048>`.
#[pliron_attr(
    name = "mkg.slice_range",
    format = "`<dim = ` $dim `, start = ` $start `, size = ` $size `>`",
    verifier = "succ"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SliceAttr {
    pub dim: usize,
    pub start: i64,
    pub size: i64,
}

// =======================================================================
// SlidingWindowAttr
// =======================================================================

/// How many tokens a query of `mkg.attention` attends to at most, the new one included.
#[pliron_attr(name = "mkg.sliding_window", format = "$tokens", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlidingWindowAttr {
    pub tokens: i64,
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
    /// The attribute for `combiner`.
    pub const fn new(combiner: Combiner) -> Self {
        Self { combiner }
    }

    /// The combiner it holds.
    pub const fn combiner(self) -> Combiner {
        self.combiner
    }
}

// =======================================================================
// AttentionConfigAttr
// =======================================================================

/// The hyperparameters of an `mkg.decode_attention`, e.g.
/// `mkg.attn_config <heads = 16, kv_heads = 8, head_dim = 128, scale = 0.08838834764831845, eps = 1e-6>`.
#[pliron_attr(name = "mkg.attn_config", format = "$config", verifier = "succ")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionConfigAttr {
    config: AttentionConfig,
}

impl AttentionConfigAttr {
    /// The attribute for `config`.
    pub const fn new(config: AttentionConfig) -> Self {
        Self { config }
    }

    /// The configuration it holds.
    pub const fn config(self) -> AttentionConfig {
        self.config
    }
}
