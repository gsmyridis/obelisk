//! Hopper (`sm_90a`) hardware limits and tunable codegen parameters.

use crate::MkgenError;

/// Hopper (`sm_90a`, e.g. H100 SXM5) hardware ceilings checked statically before
/// emitting Mojo source.
pub const HOPPER_MAX_SMEM_BYTES: usize = 227 * 1024;
/// SMEM a schedule may spend on pages. The rest holds the channels' mbarriers, which come out
/// of the same per-CTA limit, and the padding that aligns the page pool to 128 bytes.
pub const HOPPER_PAGE_POOL_BYTES: usize = HOPPER_MAX_SMEM_BYTES - 1024;
/// Size of one `mbarrier` object.
pub const MBARRIER_BYTES: usize = 8;
pub const HOPPER_MAX_THREADS_PER_CTA: u32 = 1024;
pub const HOPPER_MAX_REGS_PER_CTA: u32 = 65_536;
pub const HOPPER_WARP_SIZE: u32 = 32;
pub const HOPPER_WARPS_PER_WG: u32 = 4;
/// Row pitch granularity of a TMA tensor descriptor, in bytes.
pub const TMA_PITCH_ALIGN: usize = 16;
/// Largest TMA box extent along one dimension, in elements.
pub const TMA_MAX_BOX: i64 = 256;
/// Width of one `SWIZZLE_128B` panel, in bytes.
pub const SWIZZLE_SPAN: usize = 128;
/// Register counts `setmaxnreg` accepts.
pub const SETMAXNREG_RANGE: std::ops::RangeInclusive<u32> = 24..=256;
pub const SETMAXNREG_STEP: u32 = 8;

/// Tunable target-locked Hopper (`sm_90a`) codegen parameters (Criterion 8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopperConfig {
    /// Upper bound on the CTAs launched. The launcher clamps it to the device's SM count, because
    /// a CTA that is not resident can never signal the Events that resident CTAs spin on.
    pub num_sms: u32,
    /// L2 tile swizzle group height (`GROUP_M`) for 2D grid rasterization.
    pub group_m: u32,
    /// Also emit the unfused per-Task-family 2-kernel Mojo baseline for benchmarking (Criterion 8).
    pub emit_baseline: bool,
    /// Also emit a self-contained `main()` that cross-compiles `sm_90a` PTX (and audits registers /
    /// spills / PTX instructions on any host) and runs GPU verification + benchmark when on H100.
    pub emit_harness: bool,
    /// Default symbolic dimension size (e.g. `B = 1024`) used by the emitted harness.
    pub harness_sym_size: i64,
}

impl Default for HopperConfig {
    fn default() -> Self {
        Self {
            num_sms: 132,
            group_m: 8,
            emit_baseline: true,
            emit_harness: true,
            harness_sym_size: 1024,
        }
    }
}

impl HopperConfig {
    pub fn validate(&self) -> Result<(), MkgenError> {
        if self.num_sms == 0 {
            return Err(MkgenError::InvalidConfig {
                field: "num_sms",
                detail: "must be > 0",
            });
        }
        if self.group_m == 0 {
            return Err(MkgenError::InvalidConfig {
                field: "group_m",
                detail: "must be > 0",
            });
        }
        if self.harness_sym_size <= 0 {
            return Err(MkgenError::InvalidConfig {
                field: "harness_sym_size",
                detail: "must be > 0",
            });
        }
        Ok(())
    }
}
