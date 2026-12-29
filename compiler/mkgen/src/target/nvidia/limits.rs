//! What the hardware of all supported generations allows.
//!
//! A CTA (cooperative thread array) is the group of threads that runs on one SM. Its warps have
//! 32 threads each, and four of them form a warpgroup (WG), the unit that computes a matrix product
//! together.

/// Dynamic SMEM of one CTA.
pub const MAX_SMEM_BYTES: usize = 227 * 1024;
/// SMEM a schedule may spend on pages. The rest holds the channels' mbarriers, which come out
/// of the same per-CTA limit, and the padding that aligns the page pool to 128 bytes.
pub const PAGE_POOL_BYTES: usize = MAX_SMEM_BYTES - 1024;
/// Size of one `mbarrier` object.
pub const MBARRIER_BYTES: usize = 8;

pub const MAX_THREADS_PER_CTA: u32 = 1024;
pub const MAX_REGS_PER_CTA: u32 = 65_536;
pub const THREADS_PER_WARP: u32 = 32;
pub const WARPS_PER_WG: u32 = 4;
pub const THREADS_PER_WG: u32 = WARPS_PER_WG * THREADS_PER_WARP;
/// The fewest rows that tensor cores compute at once. A `wgmma.mma_async` always computes this many.
pub const MIN_MMA_ROWS: i64 = 64;
/// Alignment in SMEM of what TMA copies there, in bytes.
pub const TMA_PAGE_ALIGN: usize = 128;
/// Row pitch granularity of a TMA tensor descriptor, in bytes.
pub const TMA_PITCH_ALIGN: usize = 16;
/// Largest TMA box extent along one dimension, in elements.
pub const TMA_MAX_BOX: i64 = 256;
/// Width of one `SWIZZLE_128B` panel, in bytes.
pub const SWIZZLE_SPAN: usize = 128;
