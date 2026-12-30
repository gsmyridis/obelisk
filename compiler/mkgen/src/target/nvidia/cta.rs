//! The one CTA that runs the whole megakernel.
//!
//! Every SM runs one CTA from launch to exit, so all Task families share its threads, registers
//! and SMEM. Warpgroup 0, the service warpgroup, runs `@loader` on warp 0 and `@storer` on
//! warp 1. The other warpgroups run `@consumer`. A [`Generation`] may give the idle service warps a
//! job:
//!
//! ```text
//! warp   0        1        2 3    4 5 6 7   8 9 10 11
//!        @loader  @storer  idle   @consumer
//!        service warpgroup        consumer warpgroups (one or more)
//! ```
//!
//! Products whose rows share a right operand ([`shared_rhs`]) multiply on the service warpgroup too, so
//! a megakernel that has some gets another warpgroup, whose first warps load for them. No other family
//! uses it.
//!
//! Structured Tasks have no roles. They run on the consumer warps, and on the service warps too
//! if those have enough registers.

use super::{
    emit::{
        attention::CacheRing,
        gemm::{GemmForm, few_rows, shared_rhs},
    },
    generation::Generation,
    limits::{
        MAX_REGS_PER_CTA, MAX_THREADS_PER_CTA, PAGE_POOL_BYTES, THREADS_PER_WG, WARPS_PER_WG,
    },
};
use crate::{
    CodegenErr,
    plan::{GemmTask, MegakernelPlan, TaskFamily, TaskKind},
};

/// `@loader` and `@storer` need one warp each, but registers are budgeted for whole warpgroups.
pub const SERVICE_WGS: u32 = 1;

/// Registers per thread from which on the service warps also run structured Tasks, whose
/// attention kernel would spill in a small budget. How the value was chosen is not recorded; the
/// PTX audit of `emit_checks` finds spills.
const MIN_STRUCTURED_REGS: u32 = 128;

/// Smallest page pool, for a megakernel whose families need none. The reason for the value is
/// not recorded.
const MIN_POOL_BYTES: usize = 1024;

/// Registers per thread if there are three warpgroups. The 12 warps are divided among four schedulers,
/// and each has 512 registers per lane for its three. `setmaxnreg` counts in steps of 8.
///
/// So the consumers get less than their budget. That made no kernel of GPT-OSS 20B spill more: at batch
/// 4 and 16 the megakernel for an H100 spills 8 and 16 bytes per thread.
const THREE_WARPGROUPS_REGS: u32 = 168;

/// Warpgroups, register budgets and SMEM of the CTA.
#[derive(Debug, Clone, Copy)]
pub struct CtaLayout {
    pub consumer_wgs: u32,
    /// Warpgroups that only load, for products that occupy the service warpgroup: 0 or 1. They come
    /// after the consumers, and have as many registers.
    pub loader_wgs: u32,
    /// Registers per thread of the service warpgroup.
    pub service_regs: u32,
    /// Registers per thread of the consumer warpgroups.
    pub consumer_regs: u32,
    /// Size of the page pool: the most that any Task family needs.
    pub smem_bytes: usize,
}

impl CtaLayout {
    /// The CTA that `task` alone would need.
    pub fn for_gemm(task: &GemmTask) -> Self {
        Self {
            consumer_wgs: task.consumer.warps / WARPS_PER_WG,
            loader_wgs: 0,
            service_regs: task.loader.regs.max(task.storer.map_or(0, |s| s.regs)),
            consumer_regs: task.consumer.regs,
            smem_bytes: task.page_bytes(),
        }
    }

    /// The smallest CTA that can run every Task family.
    pub fn for_tasks(
        generation: &dyn Generation,
        plan: &MegakernelPlan,
    ) -> Result<Self, CodegenErr> {
        let mut merged: Option<Self> = None;
        for task in &plan.tasks {
            let Some(gemm) = task.as_gemm() else { continue };
            let own = Self::for_gemm(gemm);
            let cta = merged.map_or(own, |a| Self {
                consumer_wgs: a.consumer_wgs.max(own.consumer_wgs),
                loader_wgs: 0,
                service_regs: a.service_regs.max(own.service_regs),
                consumer_regs: a.consumer_regs.max(own.consumer_regs),
                smem_bytes: 0,
            });
            // Each family may fit alone and yet not together with the ones before it, so the
            // error names the family that made the CTA too large.
            cta.check(generation, &task.name)?;
            merged = Some(cta);
        }
        let mut cta = merged.unwrap_or_else(|| generation.cta_without_gemms());
        let shares_rhs = |task: &&TaskFamily| {
            let form = task.as_gemm().map(|g| GemmForm::of(generation, task, g));
            matches!(form, Some(GemmForm::SharedRhs))
        };
        if let Some(task) = plan.tasks.iter().find(shares_rhs) {
            cta.loader_wgs = 1;
            cta.service_regs = THREE_WARPGROUPS_REGS;
            cta.consumer_regs = THREE_WARPGROUPS_REGS;
            cta.check(generation, &task.name)?;
        }
        cta.smem_bytes = MIN_POOL_BYTES;
        for task in &plan.tasks {
            let needed_bytes = cta.pool_bytes(generation, plan, task);
            if needed_bytes > PAGE_POOL_BYTES {
                return Err(CodegenErr::SmemBudgetExceeded {
                    task: task.name.clone(),
                    needed_bytes,
                    max_bytes: PAGE_POOL_BYTES,
                });
            }
            cta.smem_bytes = cta.smem_bytes.max(needed_bytes);
        }
        Ok(cta)
    }

    pub fn threads(&self) -> u32 {
        (SERVICE_WGS + self.consumer_wgs + self.loader_wgs) * THREADS_PER_WG
    }

    pub fn regs(&self) -> u32 {
        let growing_wgs = self.consumer_wgs + self.loader_wgs;
        (SERVICE_WGS * self.service_regs + growing_wgs * self.consumer_regs) * THREADS_PER_WG
    }

    /// Whether structured Tasks also run on the service warps.
    pub fn service_runs_structured(&self) -> bool {
        self.service_regs >= MIN_STRUCTURED_REGS
    }

    /// The warps that run structured Tasks.
    pub fn structured_warps(&self) -> u32 {
        let service_wgs = if self.service_runs_structured() {
            SERVICE_WGS
        } else {
            0
        };
        (service_wgs + self.consumer_wgs) * WARPS_PER_WG
    }

    /// Checks the thread and register limits. `task` is the family that an error names.
    pub fn check(&self, generation: &dyn Generation, task: &str) -> Result<(), CodegenErr> {
        if self.threads() > MAX_THREADS_PER_CTA {
            return Err(CodegenErr::ThreadBudgetExceeded {
                task: task.to_string(),
                needed_threads: self.threads(),
                max_threads: MAX_THREADS_PER_CTA,
            });
        }
        let needed_regs = generation.launch_regs(self) * self.threads();
        if needed_regs > MAX_REGS_PER_CTA {
            return Err(CodegenErr::RegisterBudgetExceeded {
                task: task.to_string(),
                needed_regs,
                max_regs: MAX_REGS_PER_CTA,
            });
        }
        generation.check_register_split(self, task)
    }

    /// Bytes of the page pool that `task` uses on this CTA. Mbarriers live elsewhere.
    fn pool_bytes(
        &self,
        generation: &dyn Generation,
        plan: &MegakernelPlan,
        task: &TaskFamily,
    ) -> usize {
        let warps = self.structured_warps() as usize;
        match &task.kind {
            TaskKind::Gemm(g) => match GemmForm::of(generation, task, g) {
                GemmForm::FewRows(products) => few_rows::SmemLayout::of(products, g).total_bytes,
                GemmForm::SharedRhs => shared_rhs::SmemLayout::of(task, g).total_bytes,
                GemmForm::Whole | GemmForm::Split => g.page_bytes(),
            },
            TaskKind::Elementwise(_) | TaskKind::Gather(_) | TaskKind::TopKSoftmax(_) => 0,
            TaskKind::Attention(a) => {
                let ring = CacheRing::of(generation, plan, a, task.split.as_ref(), warps);
                ring.offset + ring.total_bytes()
            }
            // For each warp: its best value and where it is.
            TaskKind::Argmax(_) => warps * (size_of::<f32>() + size_of::<i32>()),
        }
    }
}
