//! Emits Hero 1 (`relu(x @ w1) @ w2`) end-to-end through
//! `mkg -> mkf -> mks -> mkt (Stage A -> Stage B) -> mkgen (Hopper sm_90a Mojo)`.
//!
//! ```sh
//! cargo run -p mkgen --example emit_hero1 [-- <out.mojo>]
//! pixi run mojo run target/mkgen/hero1_hopper.mojo
//! ```

use std::{
    error::Error,
    path::{Path, PathBuf},
};

use common::{DType, test::parse_type};
use dialect_mkf::passes::{LowerOptions, fuse_graph, lower_graph};
use dialect_mkg::ops::{GraphOp, MatmulOp, ReluOp};
use dialect_mks::{ScheduleConfig, passes::schedule_graph};
use dialect_mkt::{WarpSpecConfig, lower_mks_to_mkt, warp_specialize_graph};
use mkgen::{HopperConfig, emit_hopper_mojo};
use pliron::{context::Context, ident, op::Op, printable::Printable};

fn main() -> Result<(), Box<dyn Error>> {
    let out_path = std::env::args().nth(1).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/mkgen/hero1_hopper.mojo"),
        PathBuf::from,
    );

    let ctx = &mut Context::new();
    let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
    let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");
    let g = GraphOp::new(ctx, ident!("mlp"), vec![x_ty, w_ty, w_ty])
        .map_err(|e| e.disp(ctx).to_string())?;
    let entry = g.get_entry_block(ctx);
    let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

    let mm1 = MatmulOp::new(ctx, x, w1, DType::F16).map_err(|e| e.disp(ctx).to_string())?;
    mm1.get_operation().insert_at_back(entry, ctx);
    let rel = ReluOp::new(ctx, mm1.get_result_res(ctx)).map_err(|e| e.disp(ctx).to_string())?;
    rel.get_operation().insert_at_back(entry, ctx);
    let mm2 = MatmulOp::new(ctx, rel.get_result_res(ctx), w2, DType::F16)
        .map_err(|e| e.disp(ctx).to_string())?;
    mm2.get_operation().insert_at_back(entry, ctx);
    g.set_output(ctx, vec![mm2.get_result_res(ctx)])
        .map_err(|e| e.disp(ctx).to_string())?;

    lower_graph(ctx, g, &LowerOptions::default()).map_err(|e| e.disp(ctx).to_string())?;
    fuse_graph(ctx, g).map_err(|e| e.disp(ctx).to_string())?;
    schedule_graph(ctx, g, &ScheduleConfig::default()).map_err(|e| e.disp(ctx).to_string())?;
    let mkt = lower_mks_to_mkt(ctx, g).map_err(|e| e.disp(ctx).to_string())?;
    warp_specialize_graph(ctx, mkt, &WarpSpecConfig::default())
        .map_err(|e| e.disp(ctx).to_string())?;

    let emitted = emit_hopper_mojo(ctx, mkt, &HopperConfig::default())?;
    emitted.write(&out_path)?;
    println!(
        "Emitted Hopper sm_90a Mojo for `@{}` -> {} ({} bytes, SMEM={} KB, threads={}, regs/CTA={})",
        emitted.graph_name,
        out_path.display(),
        emitted.source.len(),
        emitted.smem_bytes / 1024,
        emitted.threads_per_cta,
        emitted.register_budget_per_cta,
    );
    Ok(())
}
