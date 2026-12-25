//! Checks a [`MegakernelPlan`] against Hopper (`sm_90a`) limits before anything is emitted.

use std::collections::HashSet;

use common::{DType, Device, Dim};

use super::config::{
    HOPPER_MAX_REGS_PER_CTA, HOPPER_MAX_SMEM_BYTES, HOPPER_MAX_THREADS_PER_CTA,
    HOPPER_PAGE_POOL_BYTES, HOPPER_WARP_SIZE, HOPPER_WARPS_PER_WG, MBARRIER_BYTES,
    SETMAXNREG_RANGE, SETMAXNREG_STEP, SWIZZLE_SPAN, TMA_MAX_BOX, TMA_PITCH_ALIGN,
};
use crate::{
    MkgenError,
    plan::{AttentionTaskSpec, BufRef, BufSpec, GemmTaskSpec, MegakernelPlan, TaskKind, TaskSpec},
};

/// Unified CTA resource allocation shared across the persistent megakernel.
#[derive(Debug, Clone, Copy)]
pub struct CtaSpec {
    /// Warpgroups dedicated to `@loader` + `@storer` (always 1 warpgroup = 4 warps = 128 threads).
    pub service_wgs: u32,
    /// Warpgroups dedicated to `@consumer` (`consumer.warps / 4`).
    pub consumer_wgs: u32,
    /// Register budget for the service warpgroup (`setmaxnreg.dec`).
    pub service_regs: u32,
    /// Register budget per consumer warpgroup (`setmaxnreg.inc`).
    pub consumer_regs: u32,
    /// Total threads per CTA (`(service_wgs + consumer_wgs) * 128`).
    pub threads_per_cta: u32,
    /// Total budgeted registers per CTA.
    pub total_regs_per_cta: u32,
    /// Peak dynamic SMEM bytes across all Task families (for `external_memory` page pool).
    pub smem_bytes: usize,
}

/// Checks every Task family, then sizes the one CTA they all share.
pub fn check_plan(plan: &MegakernelPlan) -> Result<CtaSpec, MkgenError> {
    let mut tma_bufs: HashSet<BufRef> = HashSet::new();
    for task in &plan.tasks {
        if let TaskKind::Gemm(g) = &task.kind {
            for inp in g.inputs() {
                tma_bufs.insert(inp.load.buf);
            }
            tma_bufs.insert(g.store_out.buf);
        }
    }

    let mut device = None;
    for (bref, buf) in plan
        .external_bufs
        .iter()
        .enumerate()
        .map(|(i, b)| (BufRef::External(i), b))
        .chain(
            plan.alloc_bufs
                .iter()
                .enumerate()
                .map(|(i, b)| (BufRef::Alloc(i), b)),
        )
    {
        check_buffer(buf, tma_bufs.contains(&bref))?;
        if *device.get_or_insert(buf.device) != buf.device {
            return Err(MkgenError::Unsupported {
                detail: "buffers live on different devices; one megakernel runs on one GPU"
                    .to_string(),
            });
        }
    }
    for task in &plan.tasks {
        match &task.kind {
            TaskKind::Gemm(g) => check_gemm_task(&task.name, g)?,
            TaskKind::Attention(a) => check_attention_task(&task.name, a)?,
            TaskKind::Gather(_) | TaskKind::Argmax(_) => {}
        }
    }
    unify_cta_spec(&plan.tasks)
}

/// Each lane of a warp holds `head_dim / 32` consecutive elements, as one vector.
fn check_attention_task(task_name: &str, a: &AttentionTaskSpec) -> Result<(), MkgenError> {
    let warp = i64::from(HOPPER_WARP_SIZE);
    let head_dim = a.config.head_dim;
    if head_dim % warp != 0 || !matches!(head_dim / warp, 1 | 2 | 4 | 8) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` has head_dim {head_dim}; Hopper attention needs 32, 64, 128 or 256"
            ),
        });
    }
    Ok(())
}

/// SMEM a Task family needs besides mbarriers, on a CTA with `consumer_warps`.
fn page_bytes(task: &TaskSpec, consumer_warps: u32) -> usize {
    let warps = consumer_warps as usize;
    match &task.kind {
        TaskKind::Gemm(g) => g.page_bytes(),
        TaskKind::Gather(_) => 0,
        // For each warp and query head: the peak score, the total weight and the weighted sum.
        TaskKind::Attention(a) => {
            let group = a.config.num_heads / a.config.num_kv_heads;
            warps * (group * (a.config.head_dim + 2)) as usize * size_of::<f32>()
        }
        // For each warp: its best value and where it is.
        TaskKind::Argmax(_) => warps * (size_of::<f32>() + size_of::<i32>()),
    }
}

/// TMA reads buffers through a descriptor whose row pitch must be a multiple of 16
/// bytes. Symbolic widths are checked by the launcher instead.
fn check_buffer(buf: &BufSpec, uses_tma: bool) -> Result<(), MkgenError> {
    if !matches!(buf.device, Device::Gpu(_)) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "buffer `{}` lives on {}, not on a GPU",
                buf.name, buf.device
            ),
        });
    }
    if uses_tma
        && let Some(Dim::Static(cols)) = buf.shape.last()
        && !(*cols as usize * buf.dtype.size_bytes()).is_multiple_of(TMA_PITCH_ALIGN)
    {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "buffer `{}` has rows of {cols} x {}; TMA needs a multiple of {TMA_PITCH_ALIGN} bytes",
                buf.name, buf.dtype
            ),
        });
    }
    Ok(())
}

fn check_gemm_task(task_name: &str, t: &GemmTaskSpec) -> Result<(), MkgenError> {
    let (bm, bn, bk) = (t.bm, t.bn, t.bk);
    let (in_dtype, accum_dtype, out_dtype) = (t.in_dtype, t.accum_dtype, t.out_dtype);
    let (loader_warps, consumer_warps, storer_warps) =
        (t.loader_warps, t.consumer_warps, t.storer_warps);

    if !matches!(in_dtype, DType::F16 | DType::BF16) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` input dtype `{in_dtype}` unsupported; Hopper WGMMA expects f16 or bf16"
            ),
        });
    }
    if accum_dtype != DType::F32 {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` accumulator dtype `{accum_dtype}` unsupported; expected f32"
            ),
        });
    }
    if !matches!(out_dtype, DType::F16 | DType::BF16 | DType::F32) {
        return Err(MkgenError::Unsupported {
            detail: format!("task `@{task_name}` output dtype `{out_dtype}` unsupported"),
        });
    }

    if let Some(s) = t
        .side
        .iter()
        .find(|s| !matches!(s.channel.dtype, DType::F16 | DType::BF16 | DType::F32))
    {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` side input dtype `{}` unsupported",
                s.channel.dtype
            ),
        });
    }

    if consumer_warps == 0 || !consumer_warps.is_multiple_of(HOPPER_WARPS_PER_WG) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` consumer warps ({consumer_warps}) must be a positive multiple of 4 (one Hopper warpgroup)"
            ),
        });
    }
    let consumer_wgs = consumer_warps / HOPPER_WARPS_PER_WG;
    // The service warpgroup runs `@loader` on warp 0 and `@storer` on warp 1.
    if (loader_warps, storer_warps) != (1, 1) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` asks for {loader_warps} loader and {storer_warps} storer warps; Hopper codegen supports one each"
            ),
        });
    }
    for (role, regs) in [
        ("loader", t.loader_regs),
        ("consumer", t.consumer_regs),
        ("storer", t.storer_regs),
    ] {
        if !SETMAXNREG_RANGE.contains(&regs) || !regs.is_multiple_of(SETMAXNREG_STEP) {
            return Err(MkgenError::Unsupported {
                detail: format!(
                    "task `@{task_name}` {role} budget of {regs} registers is not a multiple of {SETMAXNREG_STEP} in {SETMAXNREG_RANGE:?}, which setmaxnreg requires"
                ),
            });
        }
    }

    let min_m = i64::from(consumer_wgs) * 64;
    if bm <= 0 || bm % min_m != 0 {
        return Err(MkgenError::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: bm,
            n: bn,
            k: bk,
            consumer_wgs,
            detail: "BM must be a positive multiple of consumer_wgs * 64",
        });
    }
    if !matches!(bn, 64 | 128 | 256) {
        return Err(MkgenError::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: bm,
            n: bn,
            k: bk,
            consumer_wgs,
            detail: "BN must be 64, 128, or 256 for Hopper WGMMA",
        });
    }
    if bk <= 0 || !(bk as usize * in_dtype.size_bytes()).is_multiple_of(SWIZZLE_SPAN) {
        return Err(MkgenError::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: bm,
            n: bn,
            k: bk,
            consumer_wgs,
            detail: "BK must be a multiple of 128 bytes for SWIZZLE_128B",
        });
    }
    if [bm, bn, bk].into_iter().any(|d| d > TMA_MAX_BOX) {
        return Err(MkgenError::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: bm,
            n: bn,
            k: bk,
            consumer_wgs,
            detail: "a TMA box is at most 256 elements along each dimension",
        });
    }

    // Every consumer thread holds its share of each product, one f32 per register. More than
    // the budget would spill to local memory inside the stream loop.
    let accum_regs = t.b.len() as i64 * (bm / min_m) * (64 * bn / 128);
    if accum_regs >= i64::from(t.consumer_regs) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` accumulates {} product(s) in {accum_regs} registers per thread, over its budget of {}",
                t.b.len(),
                t.consumer_regs
            ),
        });
    }

    // Pages, two mbarriers per page, and the padding in front of the 128-byte aligned pool.
    let mbars = 2 * t.channels().map(|c| c.depth as usize).sum::<usize>();
    let needed_bytes = t.page_bytes() + mbars * MBARRIER_BYTES + SWIZZLE_SPAN;
    if needed_bytes > HOPPER_MAX_SMEM_BYTES {
        return Err(MkgenError::SmemBudgetExceeded {
            task: task_name.to_string(),
            needed_bytes,
            max_bytes: HOPPER_MAX_SMEM_BYTES,
        });
    }

    // Check Hopper CTA thread & register file budgets (1024 threads, 65536 regs).
    let service_wgs = 1u32;
    let total_threads = (service_wgs + consumer_wgs) * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE;
    if total_threads > HOPPER_MAX_THREADS_PER_CTA {
        return Err(MkgenError::ThreadBudgetExceeded {
            task: task_name.to_string(),
            needed_threads: total_threads,
            max_threads: HOPPER_MAX_THREADS_PER_CTA,
        });
    }

    let service_regs = t.loader_regs.max(t.storer_regs);
    let total_regs = service_wgs * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE * service_regs
        + consumer_wgs * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE * t.consumer_regs;
    if total_regs > HOPPER_MAX_REGS_PER_CTA {
        return Err(MkgenError::RegisterBudgetExceeded {
            task: task_name.to_string(),
            needed_regs: total_regs,
            max_regs: HOPPER_MAX_REGS_PER_CTA,
        });
    }

    Ok(())
}

fn unify_cta_spec(tasks: &[TaskSpec]) -> Result<CtaSpec, MkgenError> {
    let consumer_wgs = tasks
        .iter()
        .filter_map(TaskSpec::as_gemm)
        .map(|g| g.consumer_warps / HOPPER_WARPS_PER_WG)
        .max()
        .unwrap_or(1);
    let service_wgs = 1u32;
    let service_regs = tasks
        .iter()
        .filter_map(TaskSpec::as_gemm)
        .map(|g| g.loader_regs.max(g.storer_regs))
        .max()
        .unwrap_or(40);
    let consumer_regs = tasks
        .iter()
        .filter_map(TaskSpec::as_gemm)
        .map(|g| g.consumer_regs)
        .max()
        .unwrap_or(128);
    let structured_warps = if service_regs >= 128 {
        (service_wgs + consumer_wgs) * HOPPER_WARPS_PER_WG
    } else {
        consumer_wgs * HOPPER_WARPS_PER_WG
    };
    let mut smem_bytes = 1024;
    for task in tasks {
        let needed_bytes = page_bytes(task, structured_warps);
        if needed_bytes > HOPPER_PAGE_POOL_BYTES {
            return Err(MkgenError::SmemBudgetExceeded {
                task: task.name.clone(),
                needed_bytes,
                max_bytes: HOPPER_PAGE_POOL_BYTES,
            });
        }
        smem_bytes = smem_bytes.max(needed_bytes);
    }

    let threads_per_cta = (service_wgs + consumer_wgs) * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE;
    let total_regs_per_cta = service_wgs * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE * service_regs
        + consumer_wgs * HOPPER_WARPS_PER_WG * HOPPER_WARP_SIZE * consumer_regs;

    if total_regs_per_cta > HOPPER_MAX_REGS_PER_CTA {
        return Err(MkgenError::RegisterBudgetExceeded {
            task: tasks[0].name.clone(),
            needed_regs: total_regs_per_cta,
            max_regs: HOPPER_MAX_REGS_PER_CTA,
        });
    }

    Ok(CtaSpec {
        service_wgs,
        consumer_wgs,
        service_regs,
        consumer_regs,
        threads_per_cta,
        total_regs_per_cta,
        smem_bytes,
    })
}
