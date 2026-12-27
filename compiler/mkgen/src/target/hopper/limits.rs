//! What only Hopper hardware (`sm_90a`, e.g. H100 SXM5) asks for.

/// SMs of an H100 SXM5.
pub const NUM_SMS: u32 = 132;

/// Register counts `setmaxnreg` accepts.
pub const SETMAXNREG_RANGE: std::ops::RangeInclusive<u32> = 24..=256;
pub const SETMAXNREG_STEP: u32 = 8;

/// Rows of the result that one warpgroup computes with one `wgmma.mma_async`.
pub const WGMMA_ROWS: i64 = 64;
