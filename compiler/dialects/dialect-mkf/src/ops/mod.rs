//! The ops of `mkf`: the kernel, and the math that may stand in its body.

pub mod kernel;
pub use kernel::{KernelErr, KernelOp, YieldOp};

pub mod contract;
pub use contract::{ContractErr, ContractOp};

pub mod reduce;
pub use reduce::{ReduceErr, ReduceOp};

pub mod elementwise;
pub use elementwise::{
    AddOp, CastOp, ElementwiseErr, MaxOp, MinOp, MulOp, ReluOp, RsqrtOp, SigmoidOp, SiluOp,
    build_elementwise,
};

pub mod constant;
pub use constant::{ConstErr, ConstOp};
