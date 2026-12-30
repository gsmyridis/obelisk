//! Elementwise math inside an `mkf.kernel`.
//!
//! Operands broadcast by axis: in `mkf.mul (a, b)` with `a: {d0, d2}` and
//! `b: {d2}`, `b` is repeated along `d0`. No op says so explicitly, because
//! the axis sets already do.

pub mod unary;
pub use unary::{ReluOp, RsqrtOp, SigmoidOp, SiluOp};

pub mod binary;
pub use binary::{AddOp, MaxOp, MinOp, MulOp};

pub mod cast;
pub use cast::CastOp;

use common::{DType, impl_elementwise_ops};
use thiserror::Error;

impl_elementwise_ops! {
    Unary { Relu => ReluOp, Silu => SiluOp, Sigmoid => SigmoidOp, Rsqrt => RsqrtOp }
    Binary { Add => AddOp, Mul => MulOp, Min => MinOp, Max => MaxOp }
}

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an elementwise `mkf` op.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ElementwiseErr {
    #[error("operands and result must have one dtype; insert mkf.cast ({lhs} vs {rhs})")]
    DTypeMismatch { lhs: DType, rhs: DType },
}
