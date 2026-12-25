//! `mkgen` — Target-locked megakernel codegen from verified Stage-B `mkt.graph`
//! to Mojo GPU source.
//!
//! Currently implements the **NVIDIA Hopper (`sm_90a`)** backend:
//! - Persistent warp-specialized megakernel (`TMATensorTile`, `SharedMemBarrier`,
//!   `TensorCoreAsync` WGMMA, `warpgroup_reg_alloc`/`dealloc`, dynamic SMEM page
//!   pool, grouped-M L2 swizzle, and GPU-scope release/acquire cross-SM Events).
//! - Unfused per-Task-family baseline kernels for apples-to-apples benchmarking
//!   (Criterion 8).
//! - Static Hopper SMEM/thread/register-budget validation before emitting Mojo.
//!
//! [`plan`], [`extract`] and [`mojo`] are shared by every target and know no hardware. Each
//! module under [`target`] owns one architecture: its limits and its emitter. Targets use the
//! shared modules, never the reverse, and never each other.
//!
//! Only code that depends on the graph is emitted. The rest is the Mojo package `obelisk_rt`, in
//! `obelisk/mojo`, which emitted source imports.

pub mod extract;
pub mod host;
pub mod mojo;
pub mod plan;
mod scalar;
pub mod target;

use common::{DType, Dim};
use thiserror::Error;

pub use host::HostInit;
pub use plan::MegakernelPlan;
pub use target::hopper::{
    HOPPER_MAX_REGS_PER_CTA, HOPPER_MAX_SMEM_BYTES, HOPPER_MAX_THREADS_PER_CTA,
    HOPPER_PAGE_POOL_BYTES, HopperConfig, emit_hopper_mojo,
};

/// How a megakernel uses one of its buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    /// It fills the buffer: a result.
    Write,
    /// It updates the buffer in place: state that lives from one run to the next.
    ReadWrite,
}

/// The type of a buffer that the caller provides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    pub dtype: DType,
    pub shape: Vec<Dim>,
    pub access: Access,
}

impl BufferSpec {
    fn new(buf: &plan::BufSpec, access: Access) -> Self {
        Self {
            dtype: buf.dtype,
            shape: buf.shape.clone(),
            access,
        }
    }
}

/// Generated Mojo source plus statically computed hardware
/// resource metrics (Criteria 4, 5, and 8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedMojo {
    /// Complete Mojo source file. Built as a shared library, it is a Python module.
    pub source: String,
    /// The graph's inputs, then its outputs, in the order the module takes them.
    pub buffers: Vec<BufferSpec>,
    /// The inputs of the init graph, or none if no weight is derived.
    pub init_buffers: Vec<BufferSpec>,
    /// Sizes of the symbolic dimensions are passed in this order.
    pub sym_dims: Vec<String>,
    /// Graph symbol name (used for generated function identifiers).
    pub graph_name: String,
    /// Peak dynamic shared memory required per CTA (bytes), shared across all Task families.
    pub smem_bytes: usize,
    /// Total threads per CTA (`(service_wgs + consumer_wgs) * 128`).
    pub threads_per_cta: u32,
    /// Statically budgeted register count per CTA (`<= 65536` on H100).
    pub register_budget_per_cta: u32,
    /// Number of Task families fused into the persistent megakernel.
    pub num_task_families: usize,
    /// Number of cross-SM Event families allocated by the host launcher.
    pub num_event_families: usize,
}

/// Errors returned by `mkgen` during `mkt.graph` validation or codegen.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MkgenError {
    #[error("invalid HopperConfig `{field}`: {detail}")]
    InvalidConfig {
        field: &'static str,
        detail: &'static str,
    },
    #[error("mkt.graph verification failed before codegen: {message}")]
    VerifyFailed { message: String },
    #[error("task family `@{task}` is not warp-specialized (Stage B); run WarpSpecialize first")]
    NotWarpSpecialized { task: String },
    #[error("unsupported mkt construct: {detail}")]
    Unsupported { detail: String },
    #[error(
        "task family `@{task}` exceeds Hopper dynamic SMEM limit: needs {needed_bytes} bytes, max is {max_bytes} bytes"
    )]
    SmemBudgetExceeded {
        task: String,
        needed_bytes: usize,
        max_bytes: usize,
    },
    #[error(
        "task family `@{task}` exceeds Hopper CTA thread limit: needs {needed_threads} threads, max is {max_threads}"
    )]
    ThreadBudgetExceeded {
        task: String,
        needed_threads: u32,
        max_threads: u32,
    },
    #[error(
        "task family `@{task}` exceeds Hopper CTA register file ({needed_regs} > {max_regs}); lower role register budgets or consumer warp count"
    )]
    RegisterBudgetExceeded {
        task: String,
        needed_regs: u32,
        max_regs: u32,
    },
    #[error(
        "task family `@{task}` has invalid WGMMA shape [{m}, {n}, {k}] for {consumer_wgs} consumer warpgroup(s): {detail}"
    )]
    InvalidWgmmaShape {
        task: String,
        m: i64,
        n: i64,
        k: i64,
        consumer_wgs: u32,
        detail: &'static str,
    },
}
