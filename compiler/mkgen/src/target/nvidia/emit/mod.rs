//! Writes Mojo source from a checked [`MegakernelPlan`].
//!
//! The emitted file has these sections, one per file of this module:
//!
//! | Section | Emitted names | File |
//! |---|---|---|
//! | Imports and CTA constants | `NUM_SMS`, `SMEM_BYTES`, ... | `header.rs` |
//! | Task families | `k<id>_tasks`, `k<id>_epilogue`, `k<id>_describe` | `family.rs`, `gemm/`, `structured.rs`, `attention.rs` |
//! | Kernels | `<graph>_megakernel`, `<graph>_baseline_k<id>` | `kernels.rs` |
//! | Host code | `prepare_<graph>`, `launch_<graph>_*` | `launch.rs` |
//! | Python module | `Program`, `PyInit_<graph>` | `python_module.rs` |
//! | Checks, for tests | `reference_<graph>`, `audit_<graph>` | `reference.rs`, `audit.rs` |
//!
//! Each Task family is one Mojo function. It finds its TMA descriptors, buffers and Events in
//! two launch tables, at a cursor. Families whose code comes out identical share the function,
//! and a repeated run of them, such as the layers of a model, becomes a loop (`sharing.rs`). So
//! kernel parameters have a fixed size and code size does not grow with depth.
//!
//! What depends on the generation of the GPU comes from a [`Generation`].
//!
//! With `profile`, the Tasks also record when they go through their stages (`recording.rs`).
//!
//! The baseline kernels call the same `k<id>_tasks` as the megakernel, so comparing the two
//! measures the megakernel itself and not a different implementation (Criterion 8 in
//! `CLAUDE.md`).

pub mod attention;
mod audit;
mod events;
pub mod family;
pub mod gemm;
mod header;
mod kernels;
mod launch;
mod python_module;
pub mod recording;
mod reference;
mod sharing;
mod structured;

use self::{
    family::{FamilyOptions, LoweredFamily},
    sharing::FamilySet,
};
use super::{config::MegakernelConfig, cta::CtaLayout, generation::Generation};
use crate::{
    BufferAccess, BufferSpec, CodegenErr, EmittedMojo,
    init::InitFn,
    plan::{BufferId, MegakernelPlan, TaskKind},
    source::{SourceWriter, emit},
};

/// What every section of the file is written from.
struct Emission<'a> {
    generation: &'a dyn Generation,
    plan: &'a MegakernelPlan,
    families: FamilySet<'a>,
    cta: &'a CtaLayout,
    config: &'a MegakernelConfig,
}

impl Emission<'_> {
    /// Whether several SMs share a Task, which takes Events even without other families.
    fn has_splits(&self) -> bool {
        self.plan.tasks.iter().any(|task| task.split.is_some())
    }
}

pub fn emit_source(
    generation: &dyn Generation,
    plan: &MegakernelPlan,
    init: Option<&InitFn>,
    cta: &CtaLayout,
    config: &MegakernelConfig,
) -> Result<EmittedMojo, CodegenErr> {
    let options = FamilyOptions {
        profile: config.profile,
        early_weight_loads: config.early_weight_loads,
        structured_warps: cta.structured_warps() as usize,
        written: plan.written_buffers(),
    };
    let e = Emission {
        generation,
        plan,
        families: FamilySet::new(generation, plan, &options)?,
        cta,
        config,
    };
    let mut w = SourceWriter::new();
    header::emit_header(&mut w, &e);
    e.families.emit(&mut w);
    kernels::emit_megakernel(&mut w, &e);
    if config.emit_baseline {
        for family in e.families.distinct() {
            kernels::emit_baseline_kernel(&mut w, &e, family);
        }
    }
    launch::emit_launchers(&mut w, &e);
    if let Some(init) = init {
        emit_init_section(&mut w, plan, init);
    }
    python_module::emit_python_module(&mut w, &e, init)?;
    if config.emit_checks {
        let ptx = generation.architecture().ptx;
        let title = format!("Checks for Tests (CPU Reference & {ptx} PTX Audit)");
        emit_title(&mut w, &title);
        reference::emit_reference(&mut w, &e);
        audit::emit_audit(&mut w, &e);
    }

    let external = plan.external_buffers.iter().enumerate();
    let init_params = init.map_or(&[][..], |init| &init.params);
    Ok(EmittedMojo {
        source: w.finish(),
        buffers: external
            .map(|(i, b)| BufferSpec::new(b, access(plan, BufferId::External(i))))
            .collect(),
        init_buffers: init_params
            .iter()
            .map(|p| BufferSpec::new(p, BufferAccess::Read))
            .collect(),
        sym_dims: plan.sym_dims.clone(),
        graph_name: plan.graph_name.clone(),
        smem_bytes: cta.smem_bytes,
        threads_per_cta: cta.threads(),
        register_budget_per_cta: cta.regs(),
        task_families: e.families.all.iter().map(LoweredFamily::info).collect(),
        num_event_families: plan.events.len(),
    })
}

/// How the megakernel uses a buffer. Only attention updates buffers in place: its KV caches.
fn access(plan: &MegakernelPlan, buffer: BufferId) -> BufferAccess {
    let is_cache = |kind: &TaskKind| match kind {
        TaskKind::Attention(a) => [a.inputs.k_cache, a.inputs.v_cache].contains(&buffer),
        _ => false,
    };
    if plan.tasks.iter().any(|t| t.output() == buffer) {
        BufferAccess::Write
    } else if plan.tasks.iter().any(|t| is_cache(&t.kind)) {
        BufferAccess::ReadWrite
    } else {
        BufferAccess::Read
    }
}

/// Emits the init function, and says which buffers its results are.
fn emit_init_section(w: &mut SourceWriter, plan: &MegakernelPlan, init: &InitFn) {
    emit_title(w, "Host-Side Init (runs once, after the weights load)");
    for &(result, buffer) in &init.fills {
        emit!(
            w,
            "# Result {result} of `run_{}` is `{}` of `@{}`.",
            init.name,
            plan.external_buffers[buffer].name,
            plan.graph_name
        );
    }
    w.blank();
    w.append(&init.source);
    w.blank();
}

/// Emits the banner that starts a section.
fn emit_title(w: &mut SourceWriter, title: &str) {
    let rule = "# =======================================================================";
    emit!(w, "{rule}\n# {title}\n{rule}");
}

/// A Mojo `Bool` literal.
fn bool_literal(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
