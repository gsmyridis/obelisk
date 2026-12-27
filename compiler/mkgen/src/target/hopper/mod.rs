//! NVIDIA Hopper (`sm_90a`): the only target so far.
//!
//! [`emit_hopper_mojo`] shares Tasks among idle SMs, extracts the plan, checks it against the
//! hardware and writes Mojo.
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
use dialect_mkt::{GraphOp, SplitConfig, split_reductions};
use pliron::{context::Context, op::Op, operation::Operation, printable::Printable};

use crate::{
    CodegenErr, EmittedMojo, extract::extract_plan, init::emit_init, pipeline::clone_graph,
    plan::MegakernelPlan,
};

/// Lowers a verified Stage-B (warp-specialized) [`GraphOp`] into Hopper (`sm_90a`) Mojo source.
///
/// `init` computes the inputs of `graph` that are derived from model weights, if it has any. Its
/// graph must be lowered to fused kernels. It is emitted as a host function next to the kernel.
///
/// `graph` stays as it is. How far its Tasks are split depends on `config`, so that happens on a
/// copy.
pub fn emit_hopper_mojo(
    ctx: &mut Context,
    graph: GraphOp,
    init: Option<&InitSplit>,
    config: &HopperConfig,
) -> Result<EmittedMojo, CodegenErr> {
    config.validate()?;
    let copy = clone_graph(ctx, graph);
    let plan = split_and_extract(ctx, copy, config);
    Operation::erase(copy.get_operation(), ctx);
    let plan = plan?;
    let cta = check::check_plan(&plan)?;
    let init = init.map(|split| emit_init(ctx, split, &plan)).transpose()?;
    emit::emit_source(&plan, init.as_ref(), &cta, config)
}

fn split_and_extract(
    ctx: &mut Context,
    graph: GraphOp,
    config: &HopperConfig,
) -> Result<MegakernelPlan, CodegenErr> {
    let split = SplitConfig {
        num_sms: config.num_sms,
        max_split_k: config.max_split_k,
        max_split_kv: config.max_split_kv,
        max_split_argmax: config.max_split_argmax,
        min_argmax_cols: config.min_argmax_cols,
    };
    split_reductions(ctx, graph, &split).map_err(|e| CodegenErr::VerifyFailed {
        message: e.disp(ctx).to_string(),
    })?;
    extract_plan(ctx, graph)
}
