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
    /// Vectors that each thread of a decode-attention or argmax Task loads before it uses the
    /// first one. More hide more memory latency and take more registers.
    pub loads_in_flight: u32,
    /// Maximum Split-K factor for under-utilized static-grid GEMMs (`1` disables Split-K).
    pub max_split_k: u32,
    /// Maximum Split-KV factor for under-utilized static-grid decode attention (`1` disables Split-KV).
    pub max_split_kv: u32,
    /// Also emit the unfused per-Task-family 2-kernel Mojo baseline for benchmarking (Criterion 8).
    pub emit_baseline: bool,
    /// Also emit a CPU reference and a PTX audit, for tests.
    pub emit_checks: bool,
}

impl Default for HopperConfig {
    fn default() -> Self {
        Self {
            num_sms: 132,
            group_m: 8,
            loads_in_flight: 8,
            max_split_k: 8,
            max_split_kv: 16,
            emit_baseline: true,
            emit_checks: false,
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
        if self.loads_in_flight == 0 {
            return Err(MkgenError::InvalidConfig {
                field: "loads_in_flight",
                detail: "must be > 0",
            });
        }
        if self.max_split_k == 0 {
            return Err(MkgenError::InvalidConfig {
                field: "max_split_k",
                detail: "must be > 0",
            });
        }
        if self.max_split_kv == 0 {
            return Err(MkgenError::InvalidConfig {
                field: "max_split_kv",
                detail: "must be > 0",
            });
        }
        Ok(())
    }
}
