//! Target-independent passes operating on `mkf` IR.

pub mod fuse;
pub mod lower;

pub use fuse::{FuseErr, FuseKernels, fuse_graph};
pub use lower::{LowerErr, LowerMkgToMkf, LowerOptions, lower_graph};
