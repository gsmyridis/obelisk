//! What the targets for NVIDIA GPUs share, which is most of the code generator.
//!
//! - [`generation`]: the trait with which a target fills in what its hardware does differently.
//! - [`limits`]: what the hardware allows.
//! - [`config`]: what a caller may tune about the emitted code.
//! - [`rows`]: what the tile sizes depend on.
//! - `cta`: the one CTA that all Task families share.
//! - `check`: refuses a plan that breaks a limit or that no template can express.
//! - `emit`: the templates.

pub(super) mod check;

pub mod config;
pub use config::MegakernelConfig;

pub mod cta;

pub(super) mod emit;

pub(super) mod generation;
use generation::Generation;

pub mod limits;
use limits::MIN_MMA_ROWS;

pub(super) mod rows;

use dialect_mkg::passes::InitSplit;
use dialect_mkt::{GraphOp, SplitConfig, split_reductions};
use pliron::{context::Context, op::Op, operation::Operation, printable::Printable};

use crate::{
    CodegenErr, EmittedMojo, extract::extract_plan, init::emit_init, pipeline::clone_graph,
    plan::MegakernelPlan,
};

/// Shares Tasks among idle SMs, extracts the plan, checks it against the hardware and writes Mojo.
/// See [`Target::emit_mojo`](super::Target::emit_mojo).
pub(super) fn emit_mojo(
    ctx: &mut Context,
    generation: &dyn Generation,
    graph: GraphOp,
    init: Option<&InitSplit>,
    config: &MegakernelConfig,
) -> Result<EmittedMojo, CodegenErr> {
    config.validate()?;
    let copy = clone_graph(ctx, graph);
    let plan = split_and_extract(ctx, copy, config);
    Operation::erase(copy.get_operation(), ctx);
    let plan = plan?;
    let cta = check::check_plan(generation, &plan)?;
    let init = init.map(|split| emit_init(ctx, split, &plan)).transpose()?;
    emit::emit_source(generation, &plan, init.as_ref(), &cta, config)
}

fn split_and_extract(
    ctx: &mut Context,
    graph: GraphOp,
    config: &MegakernelConfig,
) -> Result<MegakernelPlan, CodegenErr> {
    let split = SplitConfig {
        num_sms: config.num_sms,
        max_split_k: config.max_split_k,
        min_split_k_rows: MIN_MMA_ROWS as u32,
        max_split_kv: config.max_split_kv,
        kv_tokens_at_once: 8 * config.loads_in_flight,
        max_split_argmax: config.max_split_argmax,
        min_argmax_cols: config.min_argmax_cols,
    };
    split_reductions(ctx, graph, &split).map_err(|e| CodegenErr::VerifyFailed {
        message: e.disp(ctx).to_string(),
    })?;
    extract_plan(ctx, graph)
}
