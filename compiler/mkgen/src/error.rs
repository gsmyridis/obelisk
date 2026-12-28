//! Why code generation refuses a graph.

use thiserror::Error;

use crate::{plan::GemmTask, target::nvidia::limits::WARPS_PER_WG};

/// Why no source could be emitted for an `mkt.graph`.
///
/// Every case is found before any source leaves the crate: what the templates cannot express is
/// refused, never approximated.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodegenErr {
    #[error("invalid configuration `{field}`: {detail}")]
    InvalidConfig {
        field: &'static str,
        detail: &'static str,
    },
    #[error("mkt.graph verification failed before codegen: {message}")]
    VerifyFailed { message: String },
    #[error("task family `@{task}` is not warp-specialized (Stage B); run WarpSpecialize first")]
    NotWarpSpecialized { task: String },
    /// Valid IR that the plan or the target's templates have no form for.
    #[error("unsupported mkt construct: {detail}")]
    Unsupported { detail: String },
    #[error(
        "task family `@{task}` exceeds the dynamic SMEM of a CTA: needs {needed_bytes} bytes, max is {max_bytes} bytes"
    )]
    SmemBudgetExceeded {
        task: String,
        needed_bytes: usize,
        max_bytes: usize,
    },
    #[error(
        "task family `@{task}` exceeds the threads of a CTA: needs {needed_threads} threads, max is {max_threads}"
    )]
    ThreadBudgetExceeded {
        task: String,
        needed_threads: u32,
        max_threads: u32,
    },
    #[error(
        "task family `@{task}` exceeds the register file of an SM ({needed_regs} > {max_regs}); lower role register budgets or consumer warp count"
    )]
    RegisterBudgetExceeded {
        task: String,
        needed_regs: u32,
        max_regs: u32,
    },
    #[error(
        "task family `@{task}` has a tile [{m}, {n}, {k}] that {consumer_wgs} consumer warpgroup(s) cannot compute: {detail}"
    )]
    InvalidMmaShape {
        task: String,
        m: i64,
        n: i64,
        k: i64,
        consumer_wgs: u32,
        detail: &'static str,
    },
}

impl CodegenErr {
    pub(crate) fn unsupported(detail: impl Into<String>) -> Self {
        Self::Unsupported {
            detail: detail.into(),
        }
    }

    pub(crate) fn invalid_mma_shape(task: &str, t: &GemmTask, detail: &'static str) -> Self {
        Self::InvalidMmaShape {
            task: task.to_string(),
            m: t.bm,
            n: t.bn,
            k: t.bk,
            consumer_wgs: t.consumer.warps / WARPS_PER_WG,
            detail,
        }
    }
}
