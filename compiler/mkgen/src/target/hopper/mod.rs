//! NVIDIA Hopper (`sm_90a`): the only target so far.
//!
//! [`emit_hopper_mojo`] extracts the plan, checks it against the hardware and writes Mojo.
//!
//! - [`limits`]: what the hardware allows.
//! - [`config`]: what a caller may tune about the emitted code.
//! - [`policy`]: the tile sizes and register budgets that the earlier stages use for Hopper.
//! - `cta`: the one CTA that all Task families share.
//! - `check`: refuses a plan that breaks a limit or that no template can express.
//! - `emit`: the templates.

mod check;

pub mod config;
pub use config::HopperConfig;

mod cta;

mod emit;

pub mod limits;

pub mod policy;
pub use policy::choose_configs;

#[cfg(test)]
mod tests;

use dialect_mkg::passes::InitSplit;
use dialect_mkt::GraphOp;
use pliron::context::Context;

use crate::{CodegenErr, EmittedMojo, extract::extract_plan, init::emit_init};

/// Lowers a verified Stage-B (warp-specialized) [`GraphOp`] into Hopper (`sm_90a`) Mojo source.
///
/// `init` computes the inputs of `graph` that are derived from model weights, if it has any. Its
/// graph must be lowered to fused kernels. It is emitted as a host function next to the kernel.
pub fn emit_hopper_mojo(
    ctx: &Context,
    graph: GraphOp,
    init: Option<&InitSplit>,
    config: &HopperConfig,
) -> Result<EmittedMojo, CodegenErr> {
    config.validate()?;
    let plan = extract_plan(ctx, graph)?;
    let cta = check::check_plan(&plan)?;
    let init = init.map(|split| emit_init(ctx, split, &plan)).transpose()?;
    emit::emit_source(&plan, init.as_ref(), &cta, config)
}
