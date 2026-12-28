//! What only Blackwell hardware (`sm_100a`, e.g. B200) asks for.

/// SMs of a B200.
pub const NUM_SMS: u32 = 148;

/// Columns of tensor memory of one CTA. A product takes one per column of the result.
pub const MAX_TENSOR_MEMORY_COLUMNS: u32 = 512;
/// The smallest allocation. All are powers of two.
pub const MIN_TENSOR_MEMORY_COLUMNS: u32 = 32;

/// Registers that one thread can have.
pub const MAX_REGS_PER_THREAD: u32 = 256;
