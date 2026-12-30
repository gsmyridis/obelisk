//! Checks a [`MegakernelPlan`] against the hardware's limits before anything is emitted.
//!
//! The plan is target-neutral, so it may ask for what this hardware or its templates cannot do.
//! `mojo build` would find some of that late, and some not at all: registers over the budget, for
//! example, spill to slow memory without an error.

use std::collections::HashSet;

use common::{DType, Device, Dim};

use super::{
    cta::CtaLayout,
    emit::gemm::{GemmForm, few_rows, shared_rhs},
    generation::Generation,
    limits::{
        MAX_SMEM_BYTES, MBARRIER_BYTES, SWIZZLE_SPAN, THREADS_PER_WARP, TMA_MAX_BOX,
        TMA_PITCH_ALIGN, WARPS_PER_WG,
    },
};
use crate::{
    CodegenErr, mojo,
    plan::{
        AttentionTask, Buffer, BufferId, GemmTask, MegakernelPlan, RhsFormat, TaskFamily, TaskKind,
        TileInput, TopKSoftmaxTask,
    },
};

/// Checks every buffer and Task family, then sizes the one CTA they all share.
pub fn check_plan(
    generation: &dyn Generation,
    plan: &MegakernelPlan,
) -> Result<CtaLayout, CodegenErr> {
    let tma_buffers = tma_buffers(plan);
    let mut device = None;
    for (id, buffer) in plan.buffers() {
        check_buffer(buffer, tma_buffers.contains(&id))?;
        if *device.get_or_insert(buffer.device) != buffer.device {
            return Err(CodegenErr::unsupported(
                "buffers live on different devices; one megakernel runs on one GPU",
            ));
        }
    }
    let mut written = HashSet::new();
    for task in &plan.tasks {
        match &task.kind {
            TaskKind::Gemm(g) => check_gemm(generation, plan, task, g, &written)?,
            TaskKind::Attention(a) => {
                check_attention(&task.name, a)?;
                check_early_loads(&task.name, a, &written)?;
            }
            TaskKind::TopKSoftmax(t) => check_top_k_softmax(plan, &task.name, t)?,
            TaskKind::Elementwise(_) | TaskKind::Gather(_) | TaskKind::Argmax(_) => {}
        }
        written.extend(task.written());
    }
    CtaLayout::for_tasks(generation, plan)
}

/// Buffers that a GEMM family moves tiles of, each through a TMA descriptor.
pub fn tma_buffers(plan: &MegakernelPlan) -> HashSet<BufferId> {
    plan.tasks
        .iter()
        .filter_map(|task| task.as_gemm())
        .flat_map(|g| {
            let tiles = g.inputs().map(|i| i.load.buffer).chain([g.store.buffer]);
            tiles.collect::<Vec<_>>()
        })
        .collect()
}

/// TMA reads buffers through a descriptor whose row pitch must be a multiple of 16
/// bytes. Symbolic widths are checked by the launcher instead.
fn check_buffer(buffer: &Buffer, uses_tma: bool) -> Result<(), CodegenErr> {
    if !matches!(buffer.device, Device::Gpu(_)) {
        return Err(CodegenErr::unsupported(format!(
            "buffer `{}` lives on {}, not on a GPU",
            buffer.name, buffer.device
        )));
    }
    if uses_tma
        && let Some(Dim::Static(cols)) = buffer.shape.last()
        && !(*cols as usize * buffer.dtype.size_bytes()).is_multiple_of(TMA_PITCH_ALIGN)
    {
        return Err(CodegenErr::unsupported(format!(
            "buffer `{}` has rows of {cols} x {}; TMA needs a multiple of {TMA_PITCH_ALIGN} bytes",
            buffer.name, buffer.dtype
        )));
    }
    Ok(())
}

/// Each lane of a warp holds `head_dim / 32` consecutive elements, as one vector.
fn check_attention(task_name: &str, task: &AttentionTask) -> Result<(), CodegenErr> {
    let lanes = i64::from(THREADS_PER_WARP);
    let head_dim = task.config.head_dim;
    if head_dim % lanes != 0 || !matches!(head_dim / lanes, 1 | 2 | 4 | 8) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` has head_dim {head_dim}; the attention kernel needs 32, 64, 128 or 256"
        )));
    }
    Ok(())
}

/// Attention loads cached tokens, and what it needs to find them, before it waits for its Events.
/// So no earlier Task may have `written` any of that.
fn check_early_loads(
    task_name: &str,
    task: &AttentionTask,
    written: &HashSet<BufferId>,
) -> Result<(), CodegenErr> {
    let i = &task.inputs;
    if [i.k_cache, i.v_cache, i.pos]
        .iter()
        .any(|buffer| written.contains(buffer))
    {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` reads a cache or positions that another task writes; the attention kernel loads them before it waits"
        )));
    }
    Ok(())
}

/// One warp keeps a whole row in registers, and a lane of it for each position of the result.
fn check_top_k_softmax(
    plan: &MegakernelPlan,
    task_name: &str,
    task: &TopKSoftmaxTask,
) -> Result<(), CodegenErr> {
    // 16 values per lane. Never measured: the routers of known models have 8 to 256 columns.
    const MAX_COLS: i64 = 512;
    let [_, cols] = mojo::static_matrix(plan.buffer(task.logits));
    let [_, k] = mojo::static_matrix(plan.buffer(task.probs));
    let lanes = i64::from(THREADS_PER_WARP);
    if cols.is_none_or(|cols| cols > MAX_COLS) || k.is_none_or(|k| k > lanes) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` looks for the largest of too many columns; the kernel takes the {lanes} largest of at most {MAX_COLS}, both known at compile time"
        )));
    }
    Ok(())
}

fn check_gemm(
    generation: &dyn Generation,
    plan: &MegakernelPlan,
    task: &TaskFamily,
    t: &GemmTask,
    written: &HashSet<BufferId>,
) -> Result<(), CodegenErr> {
    let task_name = &task.name;
    check_dtypes(generation, task_name, t)?;
    check_roles(task_name, t)?;
    match GemmForm::of(generation, task, t) {
        GemmForm::FewRows(products) => {
            few_rows::check(products, task_name, t, written)?;
            return CtaLayout::for_gemm(t).check(generation, task_name);
        }
        GemmForm::SharedRhs => {
            let [_, lhs_cols] = mojo::static_matrix(plan.buffer(t.a.load.buffer));
            shared_rhs::check(task_name, t, lhs_cols, written)?;
            return CtaLayout::for_gemm(t).check(generation, task_name);
        }
        GemmForm::Whole | GemmForm::Split => {}
    }
    if !t.index_reads.is_empty() || t.side.iter().any(TileInput::is_per_row) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` reads weights chosen at run time, or a value per row, which takes tiles with few rows"
        )));
    }
    if t.rhs != RhsFormat::Plain || t.lhs_map.is_some() {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` has 4-bit weights, or changes its left operand before it multiplies, which takes tiles with few rows"
        )));
    }
    check_tile(task_name, t)?;
    generation.check_gemm(task_name, t)?;

    // Pages, the mbarriers, and the padding in front of the 128-byte aligned pool.
    let needed_bytes = t.page_bytes()
        + num_mbarriers(generation, task, t) as usize * MBARRIER_BYTES
        + SWIZZLE_SPAN;
    if needed_bytes > MAX_SMEM_BYTES {
        return Err(CodegenErr::SmemBudgetExceeded {
            task: task_name.to_string(),
            needed_bytes,
            max_bytes: MAX_SMEM_BYTES,
        });
    }
    CtaLayout::for_gemm(t).check(generation, task_name)
}

/// The mbarriers of a GEMM Task: for every page one that says it is full and one that says it is
/// empty, and then those of the generation.
pub fn num_mbarriers(generation: &dyn Generation, task: &TaskFamily, t: &GemmTask) -> u32 {
    match GemmForm::of(generation, task, t) {
        GemmForm::FewRows(products) => few_rows::num_mbarriers(products, t),
        GemmForm::SharedRhs => shared_rhs::num_mbarriers(),
        GemmForm::Whole | GemmForm::Split => t.num_page_mbarriers() + generation.extra_mbarriers(t),
    }
}

fn check_dtypes(
    generation: &dyn Generation,
    task_name: &str,
    t: &GemmTask,
) -> Result<(), CodegenErr> {
    let unsupported = |what: &str, dtype: DType, expected: &str| {
        Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` {what} dtype `{dtype}` unsupported; expected {expected}"
        )))
    };
    let is_float = |dtype| matches!(dtype, DType::F16 | DType::BF16 | DType::F32);
    let in_dtype = t.a.channel.dtype;
    if !matches!(in_dtype, DType::F16 | DType::BF16) {
        let expected = format!(
            "f16 or bf16, which {} multiplies",
            generation.architecture().mma
        );
        return unsupported("input", in_dtype, &expected);
    }
    if t.accum_dtype != DType::F32 {
        return unsupported("accumulator", t.accum_dtype, "f32");
    }
    if !is_float(t.out.dtype) {
        return unsupported("output", t.out.dtype, "f16, bf16 or f32");
    }
    let factors = t.lhs_map.iter().flat_map(|map| &map.factors);
    let mut read_in_f32 = t.side.iter().chain(factors);
    match read_in_f32.find(|s| !is_float(s.channel.dtype)) {
        Some(s) => unsupported("side input", s.channel.dtype, "f16, bf16 or f32"),
        None => Ok(()),
    }
}

fn check_roles(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    let warps = t.consumer.warps;
    if warps == 0 || !warps.is_multiple_of(WARPS_PER_WG) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` consumer warps ({warps}) must be a positive multiple of {WARPS_PER_WG} (one warpgroup)"
        )));
    }
    let mut services = t.role_budgets().filter(|(role, _)| *role != "consumer");
    if let Some((role, budget)) = services.find(|(_, budget)| budget.warps != 1) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` asks for {} {role} warps; the templates support one",
            budget.warps
        )));
    }
    Ok(())
}

/// Checks the tile sizes against TMA and what matrix products of all generations take.
fn check_tile(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    let invalid = |detail| Err(CodegenErr::invalid_mma_shape(task_name, t, detail));
    if !matches!(t.bn, 64 | 128 | 256) {
        return invalid("BN must be 64, 128, or 256");
    }
    let step_bytes = t.bk * t.a.channel.dtype.size_bytes() as i64;
    if t.bk <= 0 || step_bytes % SWIZZLE_SPAN as i64 != 0 {
        return invalid("BK must be a multiple of 128 bytes for SWIZZLE_128B");
    }
    if [t.bm, t.bn, t.bk].into_iter().any(|d| d > TMA_MAX_BOX) {
        return invalid("a TMA box is at most 256 elements along each dimension");
    }
    Ok(())
}
