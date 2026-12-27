//! The one CTA that runs the whole megakernel.
//!
//! Every SM runs one CTA from launch to exit, so all Task families share its threads, registers
//! and SMEM. Warpgroup 0, the service warpgroup, runs `@loader` on warp 0 and `@storer` on
//! warp 1. The other warpgroups run `@consumer`:
//!
//! ```text
//! warp   0        1        2 3    4 5 6 7   8 9 10 11
//!        @loader  @storer  idle   @consumer
//!        service warpgroup        consumer warpgroups (one or more)
//! ```
//!
//! Structured Tasks have no roles. They run on the consumer warps, and on the service warps too
//! if those have enough registers.

use super::limits::{
    MAX_REGS_PER_CTA, MAX_THREADS_PER_CTA, PAGE_POOL_BYTES, SETMAXNREG_STEP, THREADS_PER_WG,
    WARPS_PER_WG,
};
use crate::{
    CodegenErr,
    plan::{GemmTask, TaskFamily, TaskKind},
};

/// `@loader` and `@storer` need one warp each, but `setmaxnreg` budgets whole warpgroups.
pub const SERVICE_WGS: u32 = 1;

/// Registers per thread from which on the service warps also run structured Tasks, whose
/// attention kernel would spill in a small budget. How the value was chosen is not recorded; the
/// PTX audit of `emit_checks` finds spills.
const MIN_STRUCTURED_REGS: u32 = 128;

/// Smallest page pool, for a megakernel whose families need none. The reason for the value is
/// not recorded.
const MIN_POOL_BYTES: usize = 1024;

/// Warpgroups, register budgets and SMEM of the CTA.
#[derive(Debug, Clone, Copy)]
pub struct CtaLayout {
    pub consumer_wgs: u32,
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
            service_regs: task.loader.regs.max(task.storer.map_or(0, |s| s.regs)),
            consumer_regs: task.consumer.regs,
            smem_bytes: task.page_bytes(),
        }
    }

    /// The smallest CTA that can run every Task family.
    pub fn for_tasks(tasks: &[TaskFamily]) -> Result<Self, CodegenErr> {
        // For a graph of structured Tasks only. The origin of the budgets is not recorded.
        const WITHOUT_GEMMS: CtaLayout = CtaLayout {
            consumer_wgs: 1,
            service_regs: 40,
            consumer_regs: 128,
            smem_bytes: 0,
        };
        let mut merged: Option<Self> = None;
        for task in tasks {
            let Some(gemm) = task.as_gemm() else { continue };
            let own = Self::for_gemm(gemm);
            let cta = merged.map_or(own, |a| Self {
                consumer_wgs: a.consumer_wgs.max(own.consumer_wgs),
                service_regs: a.service_regs.max(own.service_regs),
                consumer_regs: a.consumer_regs.max(own.consumer_regs),
                smem_bytes: 0,
            });
            // Each family may fit alone and yet not together with the ones before it, so the
            // error names the family that made the CTA too large.
            cta.check(&task.name)?;
            merged = Some(cta);
        }
        let mut cta = merged.unwrap_or(WITHOUT_GEMMS);
        cta.smem_bytes = MIN_POOL_BYTES;
        for task in tasks {
            let needed_bytes = cta.pool_bytes(task);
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
        (SERVICE_WGS + self.consumer_wgs) * THREADS_PER_WG
    }

    pub fn regs(&self) -> u32 {
        (SERVICE_WGS * self.service_regs + self.consumer_wgs * self.consumer_regs) * THREADS_PER_WG
    }

    /// Registers per thread at launch, when all have the same number: the average of the budgets,
    /// rounded up to what `setmaxnreg` can count. The budgets are taken from this pool, and a pool
    /// that is too small would make the consumers wait for registers forever.
    pub fn launch_regs(&self) -> u32 {
        self.regs()
            .div_ceil(self.threads())
            .next_multiple_of(SETMAXNREG_STEP)
    }

    /// Whether structured Tasks also run on the service warps.
    pub fn service_runs_structured(&self) -> bool {
        self.service_regs >= MIN_STRUCTURED_REGS
    }

    /// Checks the thread and register limits. `task` is the family that an error names.
    pub fn check(&self, task: &str) -> Result<(), CodegenErr> {
        if self.threads() > MAX_THREADS_PER_CTA {
            return Err(CodegenErr::ThreadBudgetExceeded {
                task: task.to_string(),
                needed_threads: self.threads(),
                max_threads: MAX_THREADS_PER_CTA,
            });
        }
        let needed_regs = self.launch_regs() * self.threads();
        if needed_regs > MAX_REGS_PER_CTA {
            return Err(CodegenErr::RegisterBudgetExceeded {
                task: task.to_string(),
                needed_regs,
                max_regs: MAX_REGS_PER_CTA,
            });
        }
        // The kernel shrinks the service warpgroup and grows the consumers, and `setmaxnreg` is
        // undefined in the other direction.
        if self.service_regs > self.consumer_regs {
            return Err(CodegenErr::unsupported(format!(
                "task family `@{task}` makes the service warps need {} registers and the consumers {}; Hopper codegen only moves registers to the consumers",
                self.service_regs, self.consumer_regs
            )));
        }
        Ok(())
    }

    /// Bytes of the page pool that `task` uses on this CTA. Mbarriers live elsewhere.
    fn pool_bytes(&self, task: &TaskFamily) -> usize {
        let mut warps = self.consumer_wgs * WARPS_PER_WG;
        if self.service_runs_structured() {
            warps += SERVICE_WGS * WARPS_PER_WG;
        }
        let warps = warps as usize;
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
}
