//! Traces hero 1 (`relu(x @ w1) @ w2`) through the whole pipeline:
//! `mkg -> mkf -> mks -> mkt (Stage A) -> mkt (Stage B)`.
//!
//! ```sh
//! cargo run -p dialect-mkt --example trace_hero1 [-- <out-dir>]
//! ```
//!
//! Writes, to `<out-dir>` (default `target/trace/hero1`), one snapshot per
//! stage, each as `<stage>.dot` (def-use graph, coloured by source op
//! `matmul1` / `relu1` / `matmul2`) and `<stage>.plir` (textual IR; diff
//! consecutive files to see what a pass changed). If Graphviz's `dot` is on
//! `PATH`, it also renders `<stage>.svg` and an `index.html` showing them all.

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use common::{
    DType,
    test::parse_type,
    viz::{BindingHook, DumpDot},
};
use dialect_mkf::{
    passes::{FuseKernels, LowerMkgToMkf},
    viz::kernel_bindings,
};
use dialect_mkg::ops::{GraphOp, MatmulOp, ReluOp};
use dialect_mks::ScheduleKernels;
use dialect_mkt::passes::{WarpSpecialize, lower_mks_to_mkt};
use pliron::{
    builtin::given_names::set_block_arg_name,
    context::{Context, Ptr},
    ident,
    location::Location,
    op::Op,
    operation::Operation,
    pass::{AnalysisManager, PMConfig, Pass, Passes},
    printable::Printable,
};

/// Snapshots in pipeline order: `(tag, what produced it)`.
const STAGES: [(&str, &str); 6] = [
    ("0-mkg", "front-end"),
    ("1-lowered", "lower-mkg-to-mkf"),
    ("2-fused", "fuse-mkf-kernels"),
    ("3-scheduled", "schedule-mkf-kernels"),
    ("4-mkt-stage-a", "lower_mks_to_mkt"),
    ("5-mkt-stage-b", "warp-specialize-mkt"),
];

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir = std::env::args().nth(1).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/trace/hero1"),
        PathBuf::from,
    );
    // Start clean so files from an older pipeline don't linger.
    if out_dir.exists() {
        fs::remove_dir_all(&out_dir)?;
    }
    fs::create_dir_all(&out_dir)?;
    let out_dir = out_dir.canonicalize()?;

    let ctx = &mut Context::new();
    let graph = build_hero1(ctx);

    let hook: BindingHook = kernel_bindings;
    let snapshot = |i: usize| DumpDot::new(&out_dir, STAGES[i].0).with_bindings(hook);

    // One AnalysisManager for both pipelines, so the snapshots share a palette.
    let mut analyses = AnalysisManager::default();
    analyses.pm_data_mut().set_config(PMConfig {
        verify_after_all: true,
        ..Default::default()
    });
    let fail = |ctx: &Context, e: pliron::result::Error| e.disp(ctx).to_string();

    // mkg -> mkf -> mks, all on the `mkg.graph` root.
    let mut front = Passes::default();
    front.add_pass(snapshot(0));
    front.add_pass(LowerMkgToMkf::default());
    front.add_pass(snapshot(1));
    front.add_pass(FuseKernels);
    front.add_pass(snapshot(2));
    front.add_pass(ScheduleKernels::default());
    front.add_pass(snapshot(3));
    front
        .run(graph.get_operation(), ctx, &mut analyses)
        .map_err(|e| fail(ctx, e))?;

    // mks -> mkt builds a new `mkt.graph` root, so it runs outside a pipeline.
    let mkt = lower_mks_to_mkt(ctx, graph)
        .map_err(|e| fail(ctx, e))?
        .get_operation();
    snapshot(4)
        .run(mkt, ctx, &mut analyses)
        .map_err(|e| fail(ctx, e))?;

    let mut back = Passes::default();
    back.add_pass(WarpSpecialize::default());
    back.add_pass(snapshot(5));
    back.run(mkt, ctx, &mut analyses)
        .map_err(|e| fail(ctx, e))?;

    println!("wrote .dot and .plir snapshots to {}", out_dir.display());
    render_svgs(&out_dir)
}

/// Builds `relu(x @ w1) @ w2` with a named location per source op, the way
/// a front-end would record where each op came from.
fn build_hero1(ctx: &mut Context) -> GraphOp {
    let x_ty = parse_type(ctx, "mkg.tensor <[B, 4096], f16, gpu:0>");
    let w_ty = parse_type(ctx, "mkg.tensor <[4096, 4096], f16, gpu:0>");

    let graph = GraphOp::new(ctx, ident!("mlp"), vec![x_ty, w_ty, w_ty]).expect("graph");
    let entry = graph.get_entry_block(ctx);
    for (i, name) in ["x", "w1", "w2"].into_iter().enumerate() {
        set_block_arg_name(ctx, entry, i, Some(name.try_into().expect("identifier")));
    }
    let [x, w1, w2] = [0, 1, 2].map(|i| entry.deref(ctx).get_argument(i));

    let named = |ctx: &Context, op: Ptr<Operation>, name: &str| {
        op.deref_mut(ctx).set_loc(Location::Named {
            name: name.to_string(),
            child_loc: Box::new(Location::Unknown),
        });
        op.insert_at_back(entry, ctx);
    };

    let mm1 = MatmulOp::new(ctx, x, w1, DType::F16).expect("matmul1");
    named(ctx, mm1.get_operation(), "matmul1");
    let relu = ReluOp::new(ctx, mm1.get_result_res(ctx)).expect("relu1");
    named(ctx, relu.get_operation(), "relu1");
    let mm2 = MatmulOp::new(ctx, relu.get_result_res(ctx), w2, DType::F16).expect("matmul2");
    named(ctx, mm2.get_operation(), "matmul2");
    graph
        .set_output(ctx, vec![mm2.get_result_res(ctx)])
        .expect("output");
    graph
}

/// Renders each snapshot with Graphviz and writes an `index.html`. Skipped,
/// with a hint, when `dot` is not installed.
fn render_svgs(dir: &Path) -> Result<(), Box<dyn Error>> {
    if Command::new("dot").arg("-V").output().is_err() {
        println!("Graphviz `dot` not found; install it (`brew install graphviz`) to get SVGs.");
        return Ok(());
    }

    let mut panels = String::new();
    for (tag, after) in STAGES {
        let dot = dir.join(format!("{tag}.dot"));
        let svg = dir.join(format!("{tag}.svg"));
        let status = Command::new("dot")
            .arg("-Tsvg")
            .arg(&dot)
            .arg("-o")
            .arg(&svg)
            .status()?;
        if !status.success() {
            return Err(format!("dot failed on {}", dot.display()).into());
        }
        panels.push_str(&format!(
            "<figure><figcaption><b>{tag}</b> &mdash; after {after} \
             (<a href=\"{tag}.plir\">IR</a>)</figcaption>\
             <img src=\"{tag}.svg\"></figure>\n"
        ));
    }

    // Small graphs sit side by side; wide ones (mkt) wrap onto their own row.
    let html = format!(
        "<!doctype html><meta charset=\"utf-8\"><title>hero 1 trace</title>\n\
         <style>body{{font-family:sans-serif;margin:16px}}\
         main{{display:flex;flex-wrap:wrap;gap:32px;align-items:flex-start}}\
         figure{{margin:0;max-width:100%;overflow-x:auto}}\
         figcaption{{margin-bottom:8px}}</style>\n\
         <main>\n{panels}</main>\n"
    );
    let index = dir.join("index.html");
    fs::write(&index, html)?;
    println!("open {}", index.display());
    Ok(())
}
