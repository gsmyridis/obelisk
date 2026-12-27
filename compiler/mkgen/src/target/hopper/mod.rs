//! NVIDIA Hopper (`sm_90a`), such as the H100.
//!
//! [`policy`] has the tile sizes and register budgets that the earlier stages use, and
//! [`generation`] the templates for WGMMA. Everything else is in [`nvidia`](super::nvidia).

pub mod generation;
pub use generation::Hopper;

pub mod limits;

pub mod policy;
pub use policy::choose_configs;

#[cfg(test)]
mod tests;
