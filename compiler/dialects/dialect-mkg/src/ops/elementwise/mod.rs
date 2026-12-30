//! Elementwise `mkg` ops.
//!
//! Every op here computes each element of its result from the same element of
//! its operands. The binary ops take two operands of exactly the same type:
//! there is no implicit broadcasting. A front end that wants it inserts an
//! explicit [`BroadcastOp`](super::BroadcastOp), so shapes are never guessed.

pub mod unary;
pub use unary::{ReluOp, RsqrtOp, SigmoidOp, SiluOp};

pub mod binary;
pub use binary::{AddOp, MaxOp, MinOp, MulOp};

pub mod cast;
pub use cast::CastOp;

use common::impl_elementwise_ops;
use thiserror::Error;

impl_elementwise_ops! {
    Unary { Relu => ReluOp, Silu => SiluOp, Sigmoid => SigmoidOp, Rsqrt => RsqrtOp }
    Binary { Add => AddOp, Mul => MulOp, Min => MinOp, Max => MaxOp }
}

// =======================================================================
// Errors
// =======================================================================

/// Errors from building or verifying an elementwise `mkg` op.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ElementwiseErr {
    #[error("operands must have the same type: {lhs} vs {rhs}; insert mkg.broadcast or mkg.cast")]
    OperandTypesDiffer { lhs: String, rhs: String },
    #[error("mkg.cast must keep the shape of its operand")]
    CastChangesShape,
}
