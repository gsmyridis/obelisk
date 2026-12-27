//! NVIDIA Blackwell for data centers (`sm_100a`), such as the B200.
//!
//! [`policy`] has the tile sizes and register budgets that the earlier stages use, and
//! [`generation`] the templates for `tcgen05`. Everything else is in [`nvidia`](super::nvidia).
//!
//! Blackwell GPUs for consumers and workstations are `sm_120`. They have no tensor memory and
//! would need a target of their own.

pub mod generation;
pub use generation::Blackwell;

pub mod limits;

pub mod policy;
pub use policy::choose_configs;

#[cfg(test)]
mod tests;
