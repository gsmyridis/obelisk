//! Checks a [`MegakernelPlan`] against Hopper (`sm_90a`) limits before anything is emitted.

use common::DType;

use super::config::{
    HOPPER_MAX_REGS_PER_CTA, HOPPER_MAX_SMEM_BYTES, HOPPER_MAX_THREADS_PER_CTA, HOPPER_WARP_SIZE,
    HOPPER_WARPS_PER_WG,
};
use crate::{
    MkgenError,
    plan::{MegakernelPlan, TaskSpec},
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
    for task in &plan.tasks {
        check_task(task)?;
    }
    unify_cta_spec(&plan.tasks)
}

fn check_task(t: &TaskSpec) -> Result<(), MkgenError> {
    let task_name = &t.name;
    let (bm, bn, bk) = (t.bm, t.bn, t.bk);
    let (in_dtype, accum_dtype, out_dtype) = (t.in_dtype, t.accum_dtype, t.out_dtype);
    let (loader_warps, consumer_warps, storer_warps) =
        (t.loader_warps, t.consumer_warps, t.storer_warps);

    if !matches!(in_dtype, DType::F16 | DType::BF16) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` input dtype `{in_dtype}` unsupported; Hopper WGMMA Hero 1 expects f16 or bf16"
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

    if consumer_warps == 0 || !consumer_warps.is_multiple_of(HOPPER_WARPS_PER_WG) {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` consumer warps ({consumer_warps}) must be a positive multiple of 4 (one Hopper warpgroup)"
            ),
        });
    }
    let consumer_wgs = consumer_warps / HOPPER_WARPS_PER_WG;
    let service_warps = loader_warps + storer_warps;
    if service_warps > HOPPER_WARPS_PER_WG {
        return Err(MkgenError::Unsupported {
            detail: format!(
                "task `@{task_name}` loader ({loader_warps}) + storer ({storer_warps}) warps exceed 1 service warpgroup (4 warps)"
            ),
        });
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
    if bk <= 0 || bk % 16 != 0 || (bk as usize * in_dtype.size_bytes()) < 128 {
        return Err(MkgenError::InvalidWgmmaShape {
            task: task_name.to_string(),
            m: bm,
            n: bn,
            k: bk,
            consumer_wgs,
            detail: "BK must be a multiple of 16 and at least 128 bytes wide for SWIZZLE_128B",
        });
    }

    // Check Hopper dynamic SMEM budget (227 KB).
    let needed_bytes = t.smem_bytes;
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
        .map(|t| t.consumer_warps / HOPPER_WARPS_PER_WG)
        .max()
        .unwrap_or(2);
    let service_wgs = 1u32;
    let service_regs = tasks
        .iter()
        .map(|t| t.loader_regs.max(t.storer_regs))
        .max()
        .unwrap_or(40);
    let consumer_regs = tasks.iter().map(|t| t.consumer_regs).max().unwrap_or(232);
    let smem_bytes = tasks.iter().map(|t| t.smem_bytes).max().unwrap_or(0);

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
