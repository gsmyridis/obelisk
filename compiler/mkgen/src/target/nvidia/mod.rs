//! What the megakernels of all NVIDIA targets have in common.
//!
//! - [`limits`]: what the hardware allows.
//! - [`config`]: what a caller may tune about the emitted code.
//! - `cta`: the one CTA that all Task families share.
//! - `check`: refuses a plan that breaks a limit or that no template can express.
//! - `emit`: the templates.

pub mod check;

pub mod config;
pub use config::HopperConfig;

pub mod cta;

pub mod emit;

pub mod limits;
