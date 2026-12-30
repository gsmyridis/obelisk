//! The compile pipeline: every stage from the math to the warp-specialized task graph, in order.
//!
//! ```text
//! Mkg            whole-tensor math, as the front end built it
//! MkgRewritten   attention fused with its steps; other norms written out; algebraic rewrites;
//!                what depends only on parameters moves to an init graph
//! Mkf            one kernel per op
//! MkfFused       fused kernels
//! Mks            each kernel carries its schedule
//! MktStageA      Tasks and Events across SMs
//! MktStageB      each Task split into loader, consumer and storer
//! ```
//!
//! [`compile`] is the only place that lists the stages. A target takes part through the
//! [`ChooseConfigs`] function it passes, and turns the last stage into source. The init graph
//! stops at `MkfFused`, because it runs on the host.

use std::path::Path;

use common::{ir::clone_op, viz::DumpDot};
use dialect_mkf::{
    passes::{LowerOptions, fuse_graph, lower_graph},
    viz::kernel_bindings,
};
use dialect_mkg::{
    ops::GraphOp,
    passes::{
        InitSplit, RewriteOptions, expand_rms_norms, fuse_attention, rewrite_graph, split_init,
    },
};
use dialect_mks::{ScheduleConfig, passes::schedule_graph};
use dialect_mkt::{
    WarpSpecializeConfig, lower_mks_to_mkt, verify_mkt_graph, warp_specialize_graph,
};
use pliron::{
    arg_err_noloc,
    context::{Context, Ptr},
    irbuild::cloning::IrMapping,
    op::Op,
    operation::{Operation, verify_operation},
    pass::{AnalysisManager, Pass},
    result::Result,
};
use thiserror::Error;

/// How far a graph has been lowered. The numbers are those of `obelisk.compiler.Stage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Mkg = 0,
    MkgRewritten = 1,
    Mkf = 2,
    MkfFused = 3,
    Mks = 4,
    MktStageA = 5,
    MktStageB = 6,
}

impl Stage {
    const ALL: [Self; 7] = [
        Self::Mkg,
        Self::MkgRewritten,
        Self::Mkf,
        Self::MkfFused,
        Self::Mks,
        Self::MktStageA,
        Self::MktStageB,
    ];

    /// The stage with this number, if there is one.
    pub fn from_number(number: u32) -> Option<Self> {
        Self::ALL.get(number as usize).copied()
    }

    /// File name of the stage's snapshot in [`compile_and_dump`].
    fn snapshot_name(self) -> &'static str {
        match self {
            Self::Mkg => "0-mkg",
            Self::MkgRewritten => "0-mkg-rewritten",
            Self::Mkf => "1-lowered",
            Self::MkfFused => "2-fused",
            Self::Mks => "3-scheduled",
            Self::MktStageA => "4-mkt-stage-a",
            Self::MktStageB => "5-mkt-stage-b",
        }
    }
}

/// A graph at any stage: `mkg.graph` holds tensors and kernels up to [`Stage::Mks`], and
/// `mkt.graph` holds Tasks from [`Stage::MktStageA`] on.
#[derive(Clone, Copy)]
pub enum StageGraph {
    Mkg(GraphOp),
    Mkt(dialect_mkt::GraphOp),
}

impl StageGraph {
    /// `op` as a graph, or `None` if it is another op.
    pub fn from_operation(ctx: &Context, op: Ptr<Operation>) -> Option<Self> {
        if let Some(graph) = Operation::get_op::<GraphOp>(op, ctx) {
            Some(Self::Mkg(graph))
        } else {
            Operation::get_op::<dialect_mkt::GraphOp>(op, ctx).map(Self::Mkt)
        }
    }

    pub fn operation(self) -> Ptr<Operation> {
        match self {
            Self::Mkg(graph) => graph.get_operation(),
            Self::Mkt(graph) => graph.get_operation(),
        }
    }

    /// Runs every check that the graph's dialect has.
    pub fn verify(self, ctx: &Context) -> Result<()> {
        match self {
            // `verify_operation` also checks that values are defined before they are used,
            // which matters for IR parsed from text.
            Self::Mkg(graph) => verify_operation(graph.get_operation(), ctx),
            Self::Mkt(graph) => verify_mkt_graph(ctx, graph),
        }
    }
}

/// The parameters of the scheduling and warp-specialization stages.
pub struct StageConfigs {
    pub schedule: ScheduleConfig,
    pub warps: WarpSpecializeConfig,
}

/// A target's policy: picks the parameters for a graph at [`Stage::MkfFused`].
pub type ChooseConfigs = fn(&Context, GraphOp) -> StageConfigs;

/// Why a graph could not be lowered further.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("this target has no stage after `mkf_fused`: its code is emitted from the fused kernels")]
pub struct NoSchedule;

/// What a caller decides about a compilation.
pub struct CompileOptions<'a> {
    /// Whether each graph input is a parameter, fixed before the graph first runs. Whatever
    /// depends only on parameters moves into the init graph.
    pub params: &'a [bool],
    pub rewrites: RewriteOptions,
    /// The policy of the target, or `None` if it has no schedule for `mks`. A graph can then only be
    /// lowered to [`Stage::MkfFused`].
    pub choose_configs: Option<ChooseConfigs>,
}

/// A compiled graph.
pub struct Compiled {
    pub graph: StageGraph,
    /// Computes the inputs of `graph` that are derived from parameters, if there are any.
    pub init: Option<InitSplit>,
}

/// Lowers a copy of `source` up to and including the stage `last`. Verifies the result of every
/// stage.
pub fn compile(
    ctx: &mut Context,
    source: GraphOp,
    options: &CompileOptions,
    last: Stage,
) -> Result<Compiled> {
    compile_with(ctx, source, options, last, |_, _, _| Ok(()))
}

/// Runs every stage that the target has and writes the result of each to `dir`, as text (`<stage>.plir`) and as a
/// diagram (`<stage>.dot`). An init graph is written once, as `0-mkg-init`.
pub fn compile_and_dump(
    ctx: &mut Context,
    source: GraphOp,
    options: &CompileOptions,
    dir: &Path,
) -> Result<()> {
    // The snapshots share this manager, which holds the color of each source op.
    let mut analyses = AnalysisManager::default();
    let mut dump = |ctx: &mut Context, name: &str, op| {
        DumpDot::new(dir, name)
            .with_bindings(kernel_bindings)
            .run(op, ctx, &mut analyses)
    };
    let last = match options.choose_configs {
        Some(_) => Stage::MktStageB,
        None => Stage::MkfFused,
    };
    compile_with(ctx, source, options, last, |ctx, stage, compiled| {
        if stage == Stage::MkgRewritten
            && let Some(split) = &compiled.init
        {
            dump(ctx, "0-mkg-init", split.init.get_operation())?;
        }
        dump(ctx, stage.snapshot_name(), compiled.graph.operation())?;
        Ok(())
    })?;
    Ok(())
}

/// [`compile`], calling `observe` after each stage.
fn compile_with(
    ctx: &mut Context,
    source: GraphOp,
    options: &CompileOptions,
    last: Stage,
    mut observe: impl FnMut(&mut Context, Stage, &Compiled) -> Result<()>,
) -> Result<Compiled> {
    // Verifies and reports a finished stage. Returns whether it was the last.
    let mut finish = |ctx: &mut Context, stage: Stage, compiled: &Compiled| -> Result<bool> {
        compiled.graph.verify(ctx)?;
        if let Some(split) = &compiled.init {
            StageGraph::Mkg(split.init).verify(ctx)?;
        }
        observe(ctx, stage, compiled)?;
        Ok(stage == last)
    };

    StageGraph::Mkg(source).verify(ctx)?;
    let main = clone_graph(ctx, source);
    let mut compiled = Compiled {
        graph: StageGraph::Mkg(main),
        init: None,
    };
    if finish(ctx, Stage::Mkg, &compiled)? {
        return Ok(compiled);
    }

    fuse_attention(ctx, main)?;
    expand_rms_norms(ctx, main)?;
    rewrite_graph(ctx, main, options.params, &options.rewrites)?;
    compiled.init = split_init(ctx, main, options.params)?;
    if finish(ctx, Stage::MkgRewritten, &compiled)? {
        return Ok(compiled);
    }

    let init = compiled.init.as_ref().map(|split| split.init);
    for graph in std::iter::once(main).chain(init) {
        lower_graph(ctx, graph, &LowerOptions::default())?;
    }
    if finish(ctx, Stage::Mkf, &compiled)? {
        return Ok(compiled);
    }

    for graph in std::iter::once(main).chain(init) {
        fuse_graph(ctx, graph)?;
    }
    if finish(ctx, Stage::MkfFused, &compiled)? {
        return Ok(compiled);
    }

    let Some(choose_configs) = options.choose_configs else {
        return arg_err_noloc!(NoSchedule);
    };
    let configs = choose_configs(ctx, main);
    schedule_graph(ctx, main, &configs.schedule)?;
    if finish(ctx, Stage::Mks, &compiled)? {
        return Ok(compiled);
    }

    let tasks = lower_mks_to_mkt(ctx, main)?;
    compiled.graph = StageGraph::Mkt(tasks);
    if finish(ctx, Stage::MktStageA, &compiled)? {
        return Ok(compiled);
    }

    warp_specialize_graph(ctx, tasks, &configs.warps)?;
    finish(ctx, Stage::MktStageB, &compiled)?;
    Ok(compiled)
}

/// Copies a graph of any dialect. The copy belongs to no block.
pub(crate) fn clone_graph<G: Op>(ctx: &mut Context, graph: G) -> G {
    let clone = clone_op(ctx, graph.get_operation(), &mut IrMapping::default());
    Operation::get_op::<G>(clone, ctx).expect("a copy is of the same kind")
}
