//! Target-independent passes operating on `mkf` IR.

pub mod lower;

pub use lower::{LowerErr, LowerMkgToMkf, LowerOptions, lower_graph};
