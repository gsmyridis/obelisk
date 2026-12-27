//! Checks a [`MegakernelPlan`] against Hopper's limits before anything is emitted.
//!
//! The plan is target-neutral, so it may ask for what this hardware or its templates cannot do.
//! `mojo build` would find some of that late, and some not at all: registers over the budget, for
//! example, spill to slow memory without an error.

use std::collections::HashSet;

use common::{DType, Device, Dim};
use dialect_mkt::RoleBudget;

use super::{
    cta::CtaLayout,
    limits::{
        MAX_SMEM_BYTES, MBARRIER_BYTES, SETMAXNREG_RANGE, SETMAXNREG_STEP, SWIZZLE_SPAN,
        THREADS_PER_WARP, THREADS_PER_WG, TMA_MAX_BOX, TMA_PITCH_ALIGN, WARPS_PER_WG, WGMMA_ROWS,
    },
};
use crate::{
    CodegenErr,
    plan::{AttentionTask, Buffer, BufferId, GemmTask, MegakernelPlan, TaskKind},
};

/// Checks every buffer and Task family, then sizes the one CTA they all share.
pub fn check_plan(plan: &MegakernelPlan) -> Result<CtaLayout, CodegenErr> {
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
    for task in &plan.tasks {
        match &task.kind {
            TaskKind::Gemm(g) => check_gemm(&task.name, g)?,
            TaskKind::Attention(a) => check_attention(&task.name, a)?,
            TaskKind::Gather(_) | TaskKind::Argmax(_) => {}
        }
    }
    CtaLayout::for_tasks(&plan.tasks)
}

/// Buffers that a GEMM family moves tiles of, each through a TMA descriptor.
pub fn tma_buffers(plan: &MegakernelPlan) -> HashSet<BufferId> {
    plan.tasks
        .iter()
        .filter_map(|task| task.as_gemm())
        .flat_map(|g| g.inputs().map(|i| i.load.buffer).chain([g.store.buffer]))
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
            "task `@{task_name}` has head_dim {head_dim}; Hopper attention needs 32, 64, 128 or 256"
        )));
    }
    Ok(())
}

fn check_gemm(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    check_dtypes(task_name, t)?;
    check_roles(task_name, t)?;
    check_tile(task_name, t)?;

    // Pages, two mbarriers per page, and the padding in front of the 128-byte aligned pool.
    let num_mbarriers = 2 * t.channels().map(|c| c.depth as usize).sum::<usize>();
    let needed_bytes = t.page_bytes() + num_mbarriers * MBARRIER_BYTES + SWIZZLE_SPAN;
    if needed_bytes > MAX_SMEM_BYTES {
        return Err(CodegenErr::SmemBudgetExceeded {
            task: task_name.to_string(),
            needed_bytes,
            max_bytes: MAX_SMEM_BYTES,
        });
    }
    CtaLayout::for_gemm(t).check(task_name)
}

fn check_dtypes(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    let unsupported = |what: &str, dtype: DType, expected: &str| {
        Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` {what} dtype `{dtype}` unsupported; expected {expected}"
        )))
    };
    let is_float = |dtype| matches!(dtype, DType::F16 | DType::BF16 | DType::F32);
    let in_dtype = t.a.channel.dtype;
    if !matches!(in_dtype, DType::F16 | DType::BF16) {
        return unsupported("input", in_dtype, "f16 or bf16, which WGMMA multiplies");
    }
    if t.accum_dtype != DType::F32 {
        return unsupported("accumulator", t.accum_dtype, "f32");
    }
    if !is_float(t.out.dtype) {
        return unsupported("output", t.out.dtype, "f16, bf16 or f32");
    }
    match t.side.iter().find(|s| !is_float(s.channel.dtype)) {
        Some(s) => unsupported("side input", s.channel.dtype, "f16, bf16 or f32"),
        None => Ok(()),
    }
}

fn check_roles(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    let warps = t.consumer.warps;
    if warps == 0 || !warps.is_multiple_of(WARPS_PER_WG) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` consumer warps ({warps}) must be a positive multiple of {WARPS_PER_WG} (one Hopper warpgroup)"
        )));
    }
    let services = [("loader", Some(t.loader)), ("storer", t.storer)];
    let services = services
        .into_iter()
        .filter_map(|(role, b)| Some((role, b?)));
    if let Some((role, budget)) = services.clone().find(|(_, b)| b.warps != 1) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` asks for {} {role} warps; Hopper codegen supports one",
            budget.warps
        )));
    }
    for (role, RoleBudget { regs, .. }) in services.chain([("consumer", t.consumer)]) {
        if !SETMAXNREG_RANGE.contains(&regs) || !regs.is_multiple_of(SETMAXNREG_STEP) {
            return Err(CodegenErr::unsupported(format!(
                "task `@{task_name}` {role} budget of {regs} registers is not a multiple of {SETMAXNREG_STEP} in {SETMAXNREG_RANGE:?}, which setmaxnreg requires"
            )));
        }
    }
    Ok(())
}

/// Checks the tile sizes against WGMMA, TMA and the consumer's registers.
fn check_tile(task_name: &str, t: &GemmTask) -> Result<(), CodegenErr> {
    let consumer_wgs = t.consumer.warps / WARPS_PER_WG;
    let invalid = |detail| {
        Err(CodegenErr::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: t.bm,
            n: t.bn,
            k: t.bk,
            consumer_wgs,
            detail,
        })
    };
    // The consumer warpgroups split the rows of the tile evenly.
    let rows_per_mma = i64::from(consumer_wgs) * WGMMA_ROWS;
    if t.bm <= 0 || t.bm % rows_per_mma != 0 {
        return invalid("BM must be a positive multiple of consumer_wgs * 64");
    }
    if !matches!(t.bn, 64 | 128 | 256) {
        return invalid("BN must be 64, 128, or 256 for Hopper WGMMA");
    }
    let step_bytes = t.bk * t.a.channel.dtype.size_bytes() as i64;
    if t.bk <= 0 || step_bytes % SWIZZLE_SPAN as i64 != 0 {
        return invalid("BK must be a multiple of 128 bytes for SWIZZLE_128B");
    }
    if [t.bm, t.bn, t.bk].into_iter().any(|d| d > TMA_MAX_BOX) {
        return invalid("a TMA box is at most 256 elements along each dimension");
    }

    // Every consumer thread holds its share of each product, one f32 per register. More than
    // the budget would spill to local memory inside the stream loop.
    let regs_per_mma = WGMMA_ROWS * t.bn / i64::from(THREADS_PER_WG);
    let accum_regs = t.b.len() as i64 * (t.bm / rows_per_mma) * regs_per_mma;
    if accum_regs >= i64::from(t.consumer.regs) {
        return Err(CodegenErr::unsupported(format!(
            "task `@{task_name}` accumulates {} product(s) in {accum_regs} registers per thread, over its budget of {}",
            t.b.len(),
            t.consumer.regs
        )));
    }
    Ok(())
}
